"""
Plain Q&A with the fine-tuned model - NO retrieval (use rag_query.py for evidence-grounded answers).
Handy for sanity-checking the adapter or A/B against the base model.

    python inference.py -q "What is the mechanism of temozolomide?"
    python inference.py --model_path medical-model-output/lora-adapter
    python inference.py --base            # untuned base model
"""
import argparse
import config
config.pin_gpu_env(config.RAG_GPU_NAME)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default=config.LORA_DIR)
    ap.add_argument("--base", action="store_true", help="use the untuned base model")
    ap.add_argument("--question", "-q", default="")
    ap.add_argument("--context", default="(none provided)", help="optional evidence text to ground on")
    ap.add_argument("--max_tokens", type=int, default=400)
    ap.add_argument("--temperature", type=float, default=0.3)
    a = ap.parse_args()

    from unsloth import FastLanguageModel
    path = config.BASE_MODEL if a.base else a.model_path
    print(f"[llm] loading {path}")
    model, tok = FastLanguageModel.from_pretrained(model_name=path, max_seq_length=4096, dtype=None, load_in_4bit=True)
    FastLanguageModel.for_inference(model)

    def ask(q):
        prompt = config.build_prompt(q, a.context)
        ids = tok(prompt, return_tensors="pt").to(model.device)
        out = model.generate(**ids, max_new_tokens=a.max_tokens, do_sample=a.temperature > 0,
                             temperature=max(a.temperature, 1e-5), top_p=0.9, repetition_penalty=1.1,
                             pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    if a.question:
        print(f"\nQ: {a.question}\nA: {ask(a.question)}"); return
    print("Interactive (type 'quit' to exit)")
    while True:
        try:
            q = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in ("quit", "exit", "q"):
            break
        if q:
            print(f"\nA: {ask(q)}")

if __name__ == "__main__":
    main()
