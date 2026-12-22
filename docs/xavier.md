# NemoChonk Nano 95B-A7B en dos Jetson AGX Xavier

Mejor versión con velocidad y calidad comprobadas en dos AGX Xavier de 32 GB (sm_72, CUDA 11.4) unidas por RPC. A es la placa con `llama-server` y el modelo; B, la que ejecuta `ggml-rpc-server`.

Las dos placas deben usar binarios de este mismo commit. Los cambios nuevos vienen apagados: sin estas variables se obtiene el comportamiento de `xavier/integracion-2`.

## Variables

En A y en B:

    export GGML_CUDA_VOLTA_MMQ_FP16=64
    export GGML_CUDA_VOLTA_MMQ_FP16_TILES=4:0,16:64:2,32:64,64:64:2
    export GGML_CUDA_VOLTA_MXFP4_TAIL=1 GGML_CUDA_VOLTA_MXFP4_LOAD=1

Solo en A:

    export GGML_CUDA_LAUNCH_QUEUE_OPS=256
    export LLAMA_WARMUP_UBATCH=1
    export GGML_CUDA_RESERVE_MIB=256

Opciones de `llama-server`, además del modelo y `--rpc`:

    -ngl 99 -sm layer -ts 47/53 -b 512 -ub 512 -lm dio --ctx-checkpoints 3 -cpt 4

## Medido con llama-bench

| Prueba | Base f863e4313, ub 128 | Esta versión |
|---|---:|---:|
| pp512 | 98,7 t/s | 213,8 t/s |
| pp2048 | 109,2 t/s | 308,4 t/s |
| pp3800 | sin medir | 297,5 t/s |
| tg128 | 10,31 t/s | 13,39 t/s |

Esa corrida tenía además `GGML_SCHED_RPC_OPTIMIZE=1` y `GGML_CUDA_VOLTA_Q8_0_KERNEL`, que no cambiaron la generación y no se recomiendan. La primera puede aportar menos de 1 % en lectura.

## Calidad

El kernel FP16 de los expertos no da la misma salida bit a bit. En 25 359 posiciones pareadas de español, inglés y código, la perplejidad cambia -0,01 % contra la base, con un intervalo de 95 % de -0,09 % a +0,06 %. La cola de lanzamientos y las cargas alineadas MXFP4 dan salida idéntica.

El kernel de los expertos adapta la técnica de teselas FP16 con WMMA del proyecto de Inkling del autor.

## Volver atrás

`GGML_CUDA_VOLTA_MMQ_FP16=0`, `GGML_CUDA_VOLTA_MXFP4_TAIL=0`, `GGML_CUDA_VOLTA_MXFP4_LOAD=0` y `GGML_CUDA_LAUNCH_QUEUE_OPS=0`, o no definirlas.
