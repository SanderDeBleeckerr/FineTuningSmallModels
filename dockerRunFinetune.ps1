$root = $PWD.Path.Replace('\', '/')
$model = if ($args[0]) { $args[0] } else { "phi3" }
docker run --gpus all -it --rm `
  --env-file .env `
  -v "${root}/kb/general_questions.json:/workspace/data/general_questions.json" `
  -v "${root}/adapters:/workspace/adapters" `
  llm-training python train.py --model $model