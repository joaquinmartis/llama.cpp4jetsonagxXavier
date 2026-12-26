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

## MTP, copia y contexto largo

Estas variables se suman a las de «Variables». Con ellas la pareja de placas genera más rápido y lee hasta 128K tokens. Los pesos no cambian: el archivo se usa como viene, y no hay cuantización de los pesos ni del KV.

A y B tienen que usar binarios del mismo commit. MTP necesita el GGUF que incluye la capa MTP.

### Qué cambia respecto de la lista anterior

En A y en B:

    export GGML_CUDA_VOLTA_MMQ_FP16_MIN=5
    export GGML_CUDA_VOLTA_MOE_TOKENS=4
    export GGML_CUDA_EXACT_COLS=4
    export GGML_CUDA_GRAPH_MAX=8

Solo en A:

    export LLAMA_GRAPH_SLOTS=3
    export LLAMA_GDN_JOIN=4
    export LLAMA_PROMPT_SPLIT=400:2,800:0
    export LLAMA_OUTPUT_SPLIT=49152
    export LLAMA_LOAD_PARALLEL=1
    export LLAMA_LAZY_PREFETCH_MIB=816
    export LLAMA_RESERVE_RELEASE=1
    export LLAMA_MTP_DEVICE=0
    export LLAMA_MTP_PROMPT_ROWS=4608
    export LLAMA_MTP_VOCAB=98304
    export LLAMA_SPEC_MIN_ACCEPT=0.35

`GGML_CUDA_RESERVE_MIB=256` queda solo en A. En B se quita, porque ocupa memoria que hace falta para el contexto.

Opciones de `llama-server` que se agregan:

    -lzm on --spec-type ngram-copy,draft-mtp --spec-draft-n-max 1 --spec-ngram-copy-steps 8:3 --spec-ngram-copy-rollback

`ggml-rpc-server` escucha solo en el enlace privado entre las placas, y `llama-server` en `127.0.0.1`. El RPC no tiene autenticación: no abrirlo a otra red.

### Valores según el contexto

| Variable u opción | 4K | 128K |
|---|---|---|
| `-c` | 4096 | 131072 |
| `-ub` | 512 | 512 |
| `LLAMA_OUTPUT_SPLIT` | 49152 con MTP, 65536 sin MTP | 49152 |
| `LLAMA_MTP_VOCAB` | 98304 | 98304 |
| `LLAMA_MTP_WINDOW` | sin definir | 8192 |
| `GGML_CUDA_XAVIER_FATTN_MMA` | sin definir | 1 |
| `LLAMA_ATTN_GATHER` | 0 | 8192 |
| `LLAMA_MASK_PREFIX` | sin definir (encendida) | sin definir (encendida) |
| `LLAMA_MTP_DRAFT_ROWS` | sin definir | sin definir |
| `LLAMA_MTP_PROMPT_EARLY` | sin definir | sin definir |

### Qué hace cada una

| Variable | Dónde | Por defecto | Qué hace |
|---|---|---|---|
| `LLAMA_OUTPUT_SPLIT=N[,M]` | A | apagada | A guarda una copia de las primeras N filas de la matriz de salida y calcula esos logits; B calcula el resto. M vale para 2 a 4 salidas. Mismos pesos y mismos logits. Solo reparte lotes de hasta 16 tokens. |
| `LLAMA_PROMPT_SPLIT=400:2,800:0` | A | apagada | Corta en dos los prompts de 400 a 799 tokens. `:0` deja los más largos en microlotes de `-ub`. Cuenta los tokens que no están en la caché. |
| `LLAMA_RS_PLAIN` | A | encendida | Con la copia encendida, un token sin nada pendiente usa el grafo simple. `0` la apaga. Necesita `LLAMA_GRAPH_SLOTS`. |
| `LLAMA_MTP_VOCAB=N` | A | apagada | El borrador MTP elige entre los primeros N tokens. El modelo principal revisa cada borrador con el vocabulario completo, así que solo cambia la aceptación. |
| `LLAMA_SPEC_MIN_ACCEPT=0.35` | A | 0, nunca pausa | Pausa MTP cuando la aceptación, medida sobre 64 tokens, baja de ese valor. La cuenta ahora empieza de cero en cada consulta; antes una consulta mala dejaba a la siguiente sin MTP. |
| `-lzm on` | A | `auto`: solo tablas de más de 4 GiB | La tabla de entrada, 816 MiB, queda en el archivo en lugar de ocupar la RAM de A. Conviene que el archivo esté en NVMe. |
| `LLAMA_LAZY_ROWS_AHEAD` | A | encendida | Pide juntas las filas de cada lote, en lugar de una lectura por fila. `0` la apaga. |
| `LLAMA_LAZY_PREFETCH_MIB=816` | A | apagada | Lee por adelantado los primeros N MiB de esa tabla. |
| `LLAMA_RESERVE_RELEASE=1` | A | apagada | Devuelve lo que queda de `GGML_CUDA_RESERVE_MIB` después de la primera consulta. |
| `LLAMA_MASK_PREFIX` | A | encendida | Reemplaza la máscara de atención por un número por token. Vale para una sola conversación. `0` vuelve a la máscara. |
| `LLAMA_ATTN_GATHER=N` | A | apagada | Desde N celdas, la atención lee solo las 2048 que eligió el indexador, sin recorrer el contexto entero. Usa las mismas celdas, pero suma en otro orden: cambian los últimos bits. |
| `LLAMA_MTP_WINDOW=N` | A | apagada | La capa MTP recuerda una ventana del contexto y no todo, lo que ahorra memoria en B. El modelo principal revisa cada borrador, así que la ventana solo afecta la aceptación. Se ignora si N más el lote no es menor que el contexto. |
| `LLAMA_MTP_DRAFT_ROWS=N` | A | apagada | B elige solo el borrador MTP con una copia de N filas. Medida y no recomendada: no rindió lo esperado y ocupa unos 200 MiB en B. |
| `LLAMA_MTP_PROMPT_EARLY` | A | apagada | Lee antes el prompt para MTP. Medida y no recomendada: sube el tiempo al primer token de 1,6 a 2,6 %. |
| `LLAMA_LOAD_PARALLEL=1` | A | apagada | Carga los tensores de A y de B a la vez. |
| `GGML_CUDA_XAVIER_FATTN_MMA=1` | A y B | apagada | Usa el kernel de atención con núcleos tensoriales en lotes de 3 o más tokens. Cambia los últimos bits. |

Para pruebas, `--ab-test` en los dos programas agrega `/ab`, que cambia variables sin recargar los pesos. Cada cambio deja unos 40 MiB ocupados en A, por eso no va en uso normal ni en mediciones de memoria.

### Medido

Servidor con la configuración de 128K completa (`-c 131072`, commit 37cf84716), contra la misma pareja sin MTP, copia, salida repartida ni cortes, y con `-c 4096`:

| Prueba | Antes | Ahora | Cambio |
|---|---:|---:|---:|
| Primer token, 100 tokens | 760 ms | 756 ms | -0,6 % |
| Primer token, 512 | 2059 ms | 1873 ms | -9,0 % |
| Primer token, 2048 | 5100 ms | 4927 ms | -3,4 % |
| Primer token, 3800 | 8863 ms | 8545 ms | -3,6 % |
| Generación, chat | 14,50 t/s | 16,34 t/s | +12,7 % |
| Generación, código | 14,48 t/s | 18,12 t/s | +25,1 % |
| Generación, resumen | 14,38 t/s | 17,79 t/s | +23,7 % |
| Generación, agente | 14,39 t/s | 17,56 t/s | +22,0 % |
| Generación, editar un texto | 14,40 t/s | 24,70 t/s | +71,6 % |

El segundo token tarda más: de 72 a 113 ms con 100 tokens y de 130 a 317 ms con 2048.

Contexto largo, con `-c 131072`, MTP, copia y ventana de 8192 (una corrida por caso; la de 122 182 sin la lista es del commit 51b026083):

| Prompt | Primer token, GATHER=0 | GATHER=8192 | Generación, GATHER=0 | GATHER=8192 |
|---:|---:|---:|---:|---:|
| 15 700 | 42,5 s | 42,4 s | 16,85 t/s | 17,95 t/s |
| 31 700 | 91,7 s | 81,6 s | 16,05 t/s | 17,90 t/s |
| 122 182 | 550,9 s | 357,2 s | 11,04 t/s | 15,12 t/s |

En todos encontró los dos datos escondidos y respondió la consigna del final. Con el contexto lleno y GATHER=8192 atendió 47 consultas seguidas: cada turno nuevo empieza a responder en 0,6 a 0,7 s, y los mínimos de memoria disponible fueron 1644 MiB en A y 964 en B.

`llama-bench -r 6`, sin especulación, en t/s:

| | pp100 | pp512 | pp2048 | pp3800 | tg128 |
|---|---:|---:|---:|---:|---:|
| Sin `LLAMA_OUTPUT_SPLIT` | 146,6 | 271,8 | 423,8 | 449,0 | 14,92 |
| `LLAMA_OUTPUT_SPLIT=49152`, cortes `800:0` | 148,4 | 290,8 | 425,7 | 448,3 | 15,52 |

Calidad en 5 textos de 32K, 18 900 posiciones pareadas contra las dos opciones apagadas, con el modelo sin MTP:

| Opción | Perplejidad | IC 95 % | Mismo primer candidato |
|---|---:|---:|---:|
| `GGML_CUDA_XAVIER_FATTN_MMA=1` | -0,02 % | -0,11 a +0,06 % | 99,06 % |
| `LLAMA_ATTN_GATHER=8192` | -0,04 % | -0,10 a +0,02 % | 99,30 % |

Se midió cada una por separado, entre las posiciones 2048 y 32768. No hay medida de perplejidad con las dos juntas ni más allá de 32768. Sin ninguna de las dos, 21 de 24 textos cortos salen iguales a los de la configuración anterior.

### Conversaciones en disco

Con un solo turno (`-np 1`), alternar entre dos conversaciones obliga a leer cada una de nuevo. Con `LLAMA_CACHE_DISK_DIRECT=1` en A, la que sale se guarda en el NVMe y la que vuelve se recupera de ahí:

    export LLAMA_CACHE_DISK_DIRECT=1
    llama-server ... --cache-ram 0 --cache-disk <carpeta> --cache-disk-max-size 40960 --cache-disk-min-tokens 1024

A diferencia de `--cache-disk` solo, los estados pasan entre las placas y el archivo de a un tensor, sin una copia entera en la RAM. También sirven después de reiniciar el servidor. Los archivos contienen el texto de las conversaciones en forma de tokens: conviene una carpeta privada.

| Conversación de 44 515 tokens | Tiempo |
|---|---:|
| Leerla de nuevo | 151,2 s |
| Guardar la otra, recuperar esta y leer lo que falta | 6,6 s |

Ocupa 662 MiB en disco. Al releer el mismo tramo desde memoria o desde disco, tres de tres textos salieron iguales; si cambia el tramo que se relee, el texto puede cambiar por redondeo. Medido con B a 30 W.

### Límites conocidos

- **`LLAMA_ATTN_GATHER` antes de 37cf84716 está roto en Xavier**: el modelo solo veía las primeras 2048 celdas y perdía el final del prompt. No usarla con binarios anteriores.
- **MTP y la copia pueden cambiar el texto en contextos largos.** Es redondeo que depende de cuántos tokens van en el lote; las celdas elegidas son las mismas en los casos revisados. En la PC, con un modelo chico de pesos al azar y el kernel de atención de Xavier forzado, con prompts de 6000 y 12000 tokens y sus continuaciones, salieron iguales 10 de 12 textos sin `LLAMA_ATTN_GATHER` y 3 de 12 con ella. La diferencia media de logprob fue 0,02 y 0,05; cambiar `-ub` de 512 a 384 da 0,07. Parte viene del reparto de la suma en la atención por lista; el resto no se identificó. No se contaron textos iguales en Xavier con prompts largos.
- **Una sola conversación.** La máscara reducida, la ventana de MTP y los puntos de control están probados con una secuencia.
- **Memoria.** Con 128K, B es la placa con menos margen: llegó a 900 MiB disponibles en uso normal. Antes de cargar hay que soltar la caché de archivos del sistema: con ella ocupada, una carga se quedó sin memoria. Mantener `--cache-ram 0`.
- **El primer token a 128K tarda unos 6 minutos** si el prompt no está en la caché (9 con `LLAMA_ATTN_GATHER=0`).
- **`LLAMA_OUTPUT_SPLIT` antes de cc716bba7** baja el prefill de `llama-bench` (254 contra 449 t/s en pp3800), porque pide una salida en cada lote. Está corregido.
- **Alimentación.** Una placa se apagó de golpe leyendo 125K tokens, con la GPU al 99 % y a 63,5 °C. La causa no está probada; se sospecha de la fuente. Una lectura larga exige más tiempo seguido de GPU que el uso normal.

### Comprobar la atención sin cargar el modelo

    test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT -p 'gather,'

Compara, token por token, la atención por lista con la atención con máscara sobre las mismas celdas, de 4096 a 131072. Tienen que salir 23 casos `OK` y ninguno `not supported`.

### Volver atrás

Quitar `--spec-type` y las variables `LLAMA_MTP_*`, `LLAMA_SPEC_MIN_ACCEPT`, `LLAMA_OUTPUT_SPLIT`, `LLAMA_PROMPT_SPLIT`, `LLAMA_ATTN_GATHER` y `GGML_CUDA_XAVIER_FATTN_MMA`; poner `LLAMA_MASK_PREFIX=0`, `LLAMA_RS_PLAIN=0`, `LLAMA_LAZY_ROWS_AHEAD=0` y quitar `-lzm on`.

## Volver atrás

Sin `GGML_CUDA_VOLTA_MXFP4_SHORT`, `GGML_CUDA_BF16_AS_F32`, `LLAMA_GRAPH_SLOTS`, `LLAMA_HC_STEP`, `LLAMA_ROUTER_BF16` y `LLAMA_GDN_JOIN`. Sin `LLAMA_DENSE_TYPE` ni `LLAMA_SPLIT_PACK`, `GGML_CUDA_GDN_THREAD_COLS`, `GGML_CUDA_VOLTA_MMQ_FP16_END` y `GGML_CUDA_PAD_VEC4`; `-cpt 4`, `GGML_RPC_OVERLAP=0` y `GGML_CUDA_ASYNC_ENCODE=0`, `GGML_CUDA_VOLTA_MMQ_FP16=0`, `GGML_CUDA_VOLTA_MMQ_FP16_MIN=0`, sin `GGML_CUDA_XAVIER_Q8_0_ROUTES`, `GGML_CUDA_VOLTA_MXFP4_TAIL=0`, `GGML_CUDA_VOLTA_MXFP4_LOAD=0` y `GGML_CUDA_LAUNCH_QUEUE_OPS=0`, o no definirlas. `GGML_RPC_PREFETCH=0` en A y `GGML_RPC_GRAPH_UID=0` en B apagan los cambios de RPC que vienen encendidos.
