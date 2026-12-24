# NemoChonk Nano 95B-A7B en dos Jetson AGX Xavier

Mejor versión con velocidad y calidad comprobadas en dos AGX Xavier de 32 GB (sm_72, CUDA 11.4) unidas por RPC. A es la placa con `llama-server` y el modelo; B, la que ejecuta `ggml-rpc-server`.

Las dos placas deben usar binarios de este mismo commit. El protocolo RPC es el 16: hay que actualizar A y B juntas. La agrupación de consultas RPC y la identificación de grafos vienen encendidas; el resto se enciende con estas variables.

## Compilación

Agregar estas opciones a las habituales de CUDA, sm_72 y RPC. Dejan fuera los kernels que este modelo no usa y ahorran alrededor de 115 MiB por placa, sin costo de velocidad:

    -DGGML_CUDA_MMQ_TYPES="q8_0;mxfp4;q6_p;q5_p" -DGGML_CUDA_FA_QUANTS="f16-f16"

Para usar modelos con otros formatos, compilar sin ellas.

## Variables

En A y en B:

    export GGML_CUDA_VOLTA_MMQ_FP16=64
    export GGML_CUDA_VOLTA_MMQ_FP16_TILES=4:0,16:64:2,32:64,64:64:2
    export GGML_CUDA_VOLTA_MMQ_FP16_MIN=4
    export GGML_CUDA_VOLTA_MMQ_FP16_ACT=1
    export GGML_CUDA_XAVIER_Q8_0_ROUTES='9216x3072:64m,160f,0F;4096x3072:80m,192f,0F;4608x3072:64m,160f,0F;3072x4096:64m,256f,0F;3072x3072:80m,256f,0F;3072x12288:80m,120F96,192f,0F;12288x3072:64m,0F;1536x3072:64m,0f;3072x1536:64m,256f,0F;3072x768:88m,320f,0F;768x3072:96m,0f;72x3072:32m,72F,160f,256F,0f;24x3072:16m,127F,0f'
    export GGML_CUDA_VOLTA_MXFP4_TAIL=1 GGML_CUDA_VOLTA_MXFP4_LOAD=3
    export GGML_RPC_ONE_SEND=1
    export GGML_RPC_OVERLAP=1
    export GGML_RPC_GRAPH_CACHE=16
    export GGML_CUDA_GRAPH_MAX=4
    export GGML_CUDA_VOLTA_MXFP4_SHORT=4:1
    export GGML_CUDA_BF16_AS_F32=256
    export GGML_CUDA_GDN_THREAD_COLS=4:8
    export GGML_CUDA_VOLTA_MMQ_FP16_END=1
    export GGML_CUDA_PAD_VEC4=1
    export GGML_CUDA_VOLTA_MMVQ_QP=0
    export GGML_CUDA_RESERVE_MIB=256

Solo en A:

    export GGML_CUDA_ASYNC_ENCODE=1
    export GGML_CUDA_LAUNCH_QUEUE_OPS=256
    export GGML_SCHED_INPUT_SLOTS=1
    export GGML_RPC_PAD_KIB=16
    export LLAMA_WARMUP_UBATCH=1
    export LLAMA_SPLIT_PACK=1
    export LLAMA_GRAPH_SLOTS=2
    export LLAMA_HC_STEP=1
    export LLAMA_ROUTER_BF16=2
    export LLAMA_GDN_JOIN=1

`GGML_RPC_GRAPH_CACHE` tiene que valer lo mismo en las dos placas. `GGML_RPC_OVERLAP` y `GGML_CUDA_ASYNC_ENCODE` van juntas: B calcula un microlote mientras A calcula el anterior.

`LLAMA_ROUTER_BF16=2` agrega una copia de los ruteadores en BF16 solo si la conversión es exacta; al cargar, el registro debe decir `28 routers also as bf16 without loss`. Ningún peso pierde precisión.

Opciones de `llama-server`, además del modelo y `--rpc`:

    -ngl 99 -sm layer -ts 47/53 -b 512 -ub 512 -lm dio --ctx-checkpoints 3 -cpt 0 --checkpoint-buffers 3 --cache-ram 0

`--cache-ram 0` es necesario: por defecto el servidor puede guardar hasta 8 GiB de conversaciones en la RAM de A, que tiene alrededor de 1 GiB libre. Todas las mediciones de memoria se hicieron con la caché apagada.

`-cpt 0` guarda los puntos de control en la GPU. Con `--checkpoint-buffers 3` cada placa conserva su parte y A queda estable en unos 1680 MiB disponibles en una conversación de 30 turnos. El valor por defecto es 2 y no se midió con este binario.

Opcional: `--pre-read 8` relee la última respuesta mientras el servidor está libre, para clientes que no devuelven el razonamiento. Con 5 s de pausa el primer token baja de 0,83 a 0,45 s; sin pausa tarda 0,18 s más. Una consulta lo apaga con `"pre_read": false`. No tiene una prueba de calidad propia.

### Opcional: matrices densas en 6 bits

Solo en A, apagado por defecto:

    export LLAMA_DENSE_TYPE='.=q6_p'

Convierte las matrices densas de Q8_0 a 6 bits al cargar; el archivo del modelo no cambia. La generación sube de 13,75 a 16,13 t/s y quedan alrededor de 390 MiB más libres en A y 520 en B (mínimo en llama-bench). A cambio hay una pérdida de calidad chica pero medible: ver Calidad. Los binarios de A y B tienen que ser del mismo commit, porque el formato en memoria es propio.

Sin validar en Xavier y apagados por defecto: MTP, `--spec-type ngram-copy`, `LLAMA_PROMPT_SPLIT` y `LLAMA_CROP_LAST_LAYER`.

`ggml-rpc-server` guardaba grafos y capturas de CUDA que no volvía a usar. `GGML_RPC_GRAPH_CACHE` y `GGML_CUDA_GRAPH_MAX` limitan cuántos conserva, y la memoria de B queda estable.

## Medido con llama-bench

Esta tabla es anterior al kernel `MXFP4_SHORT`, a `LLAMA_GRAPH_SLOTS` y a los ruteadores en BF16. Con ellos y con `LLAMA_GDN_JOIN`, la generación medida en llama-server sube 8 %: ver la sección siguiente.

| Prueba | Base f863e4313, ub 128 | Versión anterior de esta rama | Esta versión | Con 6 bits (opcional) |
|---|---:|---:|---:|---:|
| pp100 | sin medir | sin medir | 144,3 t/s | 144,3 t/s |
| pp512 | 98,7 t/s | 236,8 t/s | 260,7 t/s | 262,1 t/s |
| pp2048 | 109,2 t/s | 372,5 t/s | 405,7 t/s | 407,1 t/s |
| pp3800 | sin medir | 396,1 t/s | 429,1 t/s | 430,8 t/s |
| tg128 | 10,31 t/s | 13,65 t/s | 13,75 t/s | 16,13 t/s |

## Tiempo hasta el primer token en llama-server

| Caso | Versión anterior | Esta versión |
|---|---:|---:|
| 35 tokens | 0,44 s | 0,43 s |
| 100 tokens | 0,77 s | 0,75 s |
| 250 tokens | 1,25 s | 1,22 s |
| 512 tokens | 2,09 s | 2,02 s |
| 1000 tokens | 3,08 s | 2,96 s |
| 2048 tokens | 5,24 s | 5,05 s |
| 3800 tokens | 9,15 s | 8,80 s |
| Segundo token, turnos de 35 a 250 | 0,10 s | 0,07 s |
| Generación, cinco clases de texto | 13,4 a 13,5 t/s | 14,5 t/s |

Las dos columnas usan los mismos textos y dan los mismos tokens. Medido sin los 6 bits. Memoria disponible mínima en esa carga: 1490 MiB en A y 3675 en B; en A varió hasta 290 MiB entre una carga y otra.

Sin `LLAMA_DENSE_TYPE`, el servidor da los mismos tokens que la versión anterior en las consultas comparadas.

## Calidad

Con `LLAMA_DENSE_TYPE='.=q6_p'` y el resto de esta configuración, contra la base, en 25 573 posiciones (positivo es peor):

| Texto | Cambio de perplejidad | Intervalo de 95 % |
|---|---:|---:|
| Todo | +0,24 % | +0,10 a +0,39 % |
| Español | +0,32 % | +0,11 a +0,53 % |
| Inglés | +0,28 % | +0,05 a +0,50 % |
| Código | +0,05 % | -0,29 a +0,39 % |

Sin los 6 bits, con los mismos textos, el cambio es 0,00 %, con un intervalo de -0,10 a +0,10 %. No se midieron respuestas largas ni uso de herramientas.

`-cpt 0` cambia dónde se corta el prompt y puede cambiar algún token: contra `-cpt 4`, la perplejidad varía -0,04 % en 1050 posiciones, con un intervalo de 95 % de -0,51 % a +0,44 %.

Con las teselas, `FP16_MIN=4` y las rutas de las densas juntas, contra la base y con los mismos cortes, en 25 573 posiciones:

| Lotes | Cambio de perplejidad | Intervalo de 95 % |
|---|---:|---:|
| 512 tokens | -0,08 % | -0,26 a +0,11 % |
| 9 a 128 tokens | +0,07 % | -0,04 a +0,17 % |
| 9 a 128 tokens, solo español | +0,21 % | +0,05 a +0,38 % |

El kernel FP16 de los expertos no da la misma salida bit a bit. En 25 359 posiciones pareadas de español, inglés y código, la perplejidad cambia -0,01 % contra la base, con un intervalo de 95 % de -0,09 % a +0,06 %. La cola de lanzamientos y las cargas alineadas MXFP4 dan salida idéntica. También la activación fusionada, las entradas del planificador y los cambios de RPC: con todo encendido, 1400 posiciones y 48 respuestas del servidor no cambian. Esa comprobación se hizo sin `GGML_CUDA_VOLTA_MMQ_FP16_TILES`.

El kernel de los expertos adapta la técnica de teselas FP16 con WMMA del proyecto de Inkling del autor.

## Volver atrás

Sin `GGML_CUDA_VOLTA_MXFP4_SHORT`, `GGML_CUDA_BF16_AS_F32`, `LLAMA_GRAPH_SLOTS`, `LLAMA_HC_STEP`, `LLAMA_ROUTER_BF16` y `LLAMA_GDN_JOIN`. Sin `LLAMA_DENSE_TYPE` ni `LLAMA_SPLIT_PACK`, `GGML_CUDA_GDN_THREAD_COLS`, `GGML_CUDA_VOLTA_MMQ_FP16_END` y `GGML_CUDA_PAD_VEC4`; `-cpt 4`, `GGML_RPC_OVERLAP=0` y `GGML_CUDA_ASYNC_ENCODE=0`, `GGML_CUDA_VOLTA_MMQ_FP16=0`, `GGML_CUDA_VOLTA_MMQ_FP16_MIN=0`, sin `GGML_CUDA_XAVIER_Q8_0_ROUTES`, `GGML_CUDA_VOLTA_MXFP4_TAIL=0`, `GGML_CUDA_VOLTA_MXFP4_LOAD=0` y `GGML_CUDA_LAUNCH_QUEUE_OPS=0`, o no definirlas. `GGML_RPC_PREFETCH=0` en A y `GGML_RPC_GRAPH_UID=0` en B apagan los cambios de RPC que vienen encendidos.
