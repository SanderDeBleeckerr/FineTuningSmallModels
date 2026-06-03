## Run

 docker compose up -d --build 
docker exec -it ollama ollama pull phi3
docker exec -it ollama ollama pull llama3
docker exec -it ollama ollama pull gemma2

## Test

docker exec -it ollama ollama run phi3

## Fine tuning (QLoRA/LoRA)


docker build -t llm-training ./docker/training
docker run --gpus all -it --rm \
  -v $(pwd)/data:/workspace/data \
  llm-training bash


