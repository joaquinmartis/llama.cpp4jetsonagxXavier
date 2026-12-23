# NemoChonk Nano 95B-A7B en dos Jetson AGX Xavier

Mejor versión con velocidad y calidad comprobadas en dos AGX Xavier de 32 GB (sm_72, CUDA 11.4) unidas por RPC. A es la placa con `llama-server` y el modelo; B, la que ejecuta `ggml-rpc-server`.

Las dos placas deben usar binarios de este mismo commit. El protocolo RPC es el 16: hay que actualizar A y B juntas. La agrupación de consultas RPC y la identificación de grafos vienen encendidas; el resto se enciende con estas variables.

## Variables

En A y en B:

    export GGML_CUDA_VOLTA_MMQ_FP16=64
    export GGML_CUDA_VOLTA_MMQ_FP16_TILES=4:0,16:64:2,32:64,64:64:2
    export GGML_CUDA_VOLTA_MMQ_FP16_ACT=1
    export GGML_CUDA_VOLTA_MXFP4_TAIL=1 GGML_CUDA_VOLTA_MXFP4_LOAD=1
    export GGML_RPC_ONE_SEND=1

Solo en A:

    export GGML_CUDA_LAUNCH_QUEUE_OPS=256
    export GGML_SCHED_INPUT_SLOTS=1
    export GGML_RPC_PAD_KIB=16
    export LLAMA_WARMUP_UBATCH=1
    export GGML_CUDA_RESERVE_MIB=256

Opciones de `llama-server`, además del modelo y `--rpc`:

    -ngl 99 -sm layer -ts 47/53 -b 512 -ub 512 -lm dio --ctx-checkpoints 3 -cpt 0 --cache-ram 0

`--cache-ram 0` es necesario: por defecto el servidor puede guardar hasta 8 GiB de conversaciones en la RAM de A, que tiene alrededor de 1 GiB libre. Todas las mediciones de memoria se hicieron con la caché apagada.

`-cpt 0` guarda los puntos de control en la GPU. Ocupa entre 50 y 60 MiB más por placa que `-cpt 4`.

`ggml-rpc-server` guarda ahora 32 grafos por dispositivo en lugar de 1024. Con 1333 consultas de 281 largos distintos en 40 minutos, la memoria de B quedó estable en unos 3,1 GiB disponibles; antes bajaba a 1,2 GiB en media hora.

## Medido con llama-bench

| Prueba | Base f863e4313, ub 128 | Versión anterior de esta rama | Esta versión |
|---|---:|---:|---:|
| pp512 | 98,7 t/s | 211,7 t/s | 222,8 t/s |
| pp2048 | 109,2 t/s | 302,4 t/s | 314,8 t/s |
| pp3800 | sin medir | 291,8 t/s | 330,4 t/s |
| tg128 | 10,31 t/s | 13,25 t/s | 13,55 t/s |

La última columna se midió además con `GGML_CUDA_ASYNC_ENCODE=1` y `GGML_RPC_ASYNC_SET=1`. No se recomiendan: la primera sumó alrededor de 0,5 % en lectura y la segunda no cambió la lectura. Los valores publicados antes (308,4 t/s en pp2048) incluían otras dos opciones no recomendadas.

## Tiempo hasta el primer token en llama-server

Medido sin `GGML_CUDA_VOLTA_MMQ_FP16_TILES`.

| Caso | `-cpt 4` | `-cpt 0` |
|---|---:|---:|
| Turno de chat de 100 tokens | 1,78 s | 1,28 s |
| 512 tokens | 3,06 s | 2,69 s |
| 2048 tokens | 9,12 s | 7,30 s |
| 3800 tokens | 14,73 s | 12,84 s |
| Regenerar una respuesta | 0,64 s | 0,11 s |

Es la mediana de varias consultas. Los valores de `-cpt 4` son de la versión anterior.

## Calidad

`-cpt 0` cambia dónde se corta el prompt y puede cambiar algún token: contra `-cpt 4`, la perplejidad varía -0,04 % en 1050 posiciones, con un intervalo de 95 % de -0,51 % a +0,44 %. La combinación de `-cpt 0` con `GGML_CUDA_VOLTA_MMQ_FP16_TILES` no se midió en conjunto.

El kernel FP16 de los expertos no da la misma salida bit a bit. En 25 359 posiciones pareadas de español, inglés y código, la perplejidad cambia -0,01 % contra la base, con un intervalo de 95 % de -0,09 % a +0,06 %. La cola de lanzamientos y las cargas alineadas MXFP4 dan salida idéntica. También la activación fusionada, las entradas del planificador y los cambios de RPC: con todo encendido, 1400 posiciones y 48 respuestas del servidor no cambian. Esa comprobación se hizo sin `GGML_CUDA_VOLTA_MMQ_FP16_TILES`.

El kernel de los expertos adapta la técnica de teselas FP16 con WMMA del proyecto de Inkling del autor.

## Volver atrás

`-cpt 4`, `GGML_CUDA_VOLTA_MMQ_FP16=0`, `GGML_CUDA_VOLTA_MXFP4_TAIL=0`, `GGML_CUDA_VOLTA_MXFP4_LOAD=0` y `GGML_CUDA_LAUNCH_QUEUE_OPS=0`, o no definirlas. `GGML_RPC_PREFETCH=0` en A y `GGML_RPC_GRAPH_UID=0` en B apagan los cambios de RPC que vienen encendidos.
