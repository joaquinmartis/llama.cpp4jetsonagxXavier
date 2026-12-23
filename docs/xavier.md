# NemoChonk Nano 95B-A7B en dos Jetson AGX Xavier

Mejor versión con velocidad y calidad comprobadas en dos AGX Xavier de 32 GB (sm_72, CUDA 11.4) unidas por RPC. A es la placa con `llama-server` y el modelo; B, la que ejecuta `ggml-rpc-server`.

Las dos placas deben usar binarios de este mismo commit. El protocolo RPC es el 16: hay que actualizar A y B juntas. La agrupación de consultas RPC y la identificación de grafos vienen encendidas; el resto se enciende con estas variables.

## Variables

En A y en B:

    export GGML_CUDA_VOLTA_MMQ_FP16=64
    export GGML_CUDA_VOLTA_MMQ_FP16_TILES=4:0,16:64:2,32:64,64:64:2
    export GGML_CUDA_VOLTA_MMQ_FP16_MIN=4
    export GGML_CUDA_VOLTA_MMQ_FP16_ACT=1
    export GGML_CUDA_XAVIER_Q8_0_ROUTES='9216x3072:64m,160f,0F;4096x3072:80m,192f,0F;4608x3072:64m,160f,0F;3072x4096:64m,256f,0F;3072x3072:80m,256f,0F;3072x12288:80m,120F96,192f,0F;12288x3072:64m,0F;1536x3072:64m,0f;3072x1536:64m,256f,0F;3072x768:88m,320f,0F;768x3072:96m,0f;72x3072:32m,72F,160f,256F,0f;24x3072:16m,127F,0f'
    export GGML_CUDA_VOLTA_MXFP4_TAIL=1 GGML_CUDA_VOLTA_MXFP4_LOAD=1
    export GGML_RPC_ONE_SEND=1

Solo en A:

    export GGML_CUDA_LAUNCH_QUEUE_OPS=256
    export GGML_SCHED_INPUT_SLOTS=1
    export GGML_RPC_PAD_KIB=16
    export LLAMA_WARMUP_UBATCH=1
    export GGML_CUDA_RESERVE_MIB=256

Opciones de `llama-server`, además del modelo y `--rpc`:

    -ngl 99 -sm layer -ts 47/53 -b 512 -ub 512 -lm dio --ctx-checkpoints 3 -cpt 0 --checkpoint-buffers 3 --cache-ram 0

`--cache-ram 0` es necesario: por defecto el servidor puede guardar hasta 8 GiB de conversaciones en la RAM de A, que tiene alrededor de 1 GiB libre. Todas las mediciones de memoria se hicieron con la caché apagada.

`-cpt 0` guarda los puntos de control en la GPU. Con `--checkpoint-buffers 3` cada placa conserva su parte y A queda estable en unos 1400 MiB disponibles en una conversación de 30 turnos. El valor por defecto es 2 y no se midió con este binario.

Opcional: `--pre-read 8` relee la última respuesta mientras el servidor está libre, para clientes que no devuelven el razonamiento. Con 5 s de pausa el primer token baja de 0,83 a 0,45 s; sin pausa tarda 0,18 s más. Una consulta lo apaga con `"pre_read": false`. No tiene una prueba de calidad propia.

Sin validar en Xavier y apagados por defecto: MTP y `--spec-type ngram-copy`.

`ggml-rpc-server` guarda ahora 32 grafos por dispositivo en lugar de 1024. Con 1333 consultas de 281 largos distintos en 40 minutos, la memoria de B quedó estable en unos 3,1 GiB disponibles; antes bajaba a 1,2 GiB en media hora.

## Medido con llama-bench

| Prueba | Base f863e4313, ub 128 | Versión anterior de esta rama | Esta versión |
|---|---:|---:|---:|
| pp512 | 98,7 t/s | 222,8 t/s | 234,3 t/s |
| pp2048 | 109,2 t/s | 314,8 t/s | 330,8 t/s |
| pp3800 | sin medir | 330,4 t/s | 346,2 t/s |
| tg128 | 10,31 t/s | 13,55 t/s | 13,51 t/s |

La versión anterior se midió además con `GGML_CUDA_ASYNC_ENCODE=1` y `GGML_RPC_ASYNC_SET=1`, que no se recomiendan.

## Tiempo hasta el primer token en llama-server

Medido sin `GGML_CUDA_XAVIER_Q8_0_ROUTES`. La versión anterior, también sin `GGML_CUDA_VOLTA_MMQ_FP16_TILES`.

| Caso | Versión anterior | Esta versión |
|---|---:|---:|
| Turno de chat de 100 tokens | 1,28 s | 0,83 s |
| El mismo turno, 1 s después de una respuesta | 1,26 s (92 tokens, ya con `FP16_MIN=4`) | 0,78 s (92 tokens) |
| 512 tokens | 2,69 s | 2,48 s |
| 2048 tokens | 7,30 s | 6,73 s |
| 3800 tokens | 12,84 s | 11,84 s |

## Calidad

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

`-cpt 4`, `GGML_CUDA_VOLTA_MMQ_FP16=0`, `GGML_CUDA_VOLTA_MMQ_FP16_MIN=0`, sin `GGML_CUDA_XAVIER_Q8_0_ROUTES`, `GGML_CUDA_VOLTA_MXFP4_TAIL=0`, `GGML_CUDA_VOLTA_MXFP4_LOAD=0` y `GGML_CUDA_LAUNCH_QUEUE_OPS=0`, o no definirlas. `GGML_RPC_PREFETCH=0` en A y `GGML_RPC_GRAPH_UID=0` en B apagan los cambios de RPC que vienen encendidos.
