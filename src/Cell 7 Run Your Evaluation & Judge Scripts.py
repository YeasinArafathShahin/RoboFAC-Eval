import os
os.environ["GEMINI_API_KEY"] = ""  # Optional: add via Kaggle Secrets for LLM-as-a-Judge

!python evaluate_robofac.py \
  --input /kaggle/working/robofac_run/predictions_zeroshot.jsonl \
  --output-dir /kaggle/working/eval_zeroshot

# With LLM-as-a-Judge (when GEMINI_API_KEY is set):
# !python evaluate_robofac.py \
#   --input /kaggle/working/robofac_run/predictions_qlora.jsonl \
#   --output-dir /kaggle/working/eval_qlora \
#   --enable-llm-judge \
#   --judge-model gemini-3-flash-preview