.RECIPEPREFIX := >

.PHONY: install run help

install:
>python -m pip install -r requirements.txt

run:
>bash run.sh

help:
>python sobel_gpu.py --help
