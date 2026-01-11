import os
import json
import math
import random
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer
from concurrent.futures import ProcessPoolExecutor, as_completed

# ========= 0. GLOBAL SEED & DEVICE =========
SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

CACHE_DIR = "eval_cache"
os.makedirs(CACHE_DIR, exist_ok=True)


def _news_cache_path(model_name: str, limit: int) -> str:
    safe = model_name.replace("/", "_").replace(" ", "_")
    return os.path.join(CACHE_DIR, f"news_{safe}_limit{limit}.json")

def load_news_eval_for_model(model_name: str, limit: int):
    path = _news_cache_path(model_name, limit)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def save_news_eval_for_model(model_name: str, limit: int, data):
    path = _news_cache_path(model_name, limit)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


# ========= 1. MODELS TO COMPARE =========
models_to_compare = [
    {
        "name": "Qwen2.5-0.5B_FT_GRPO",
        "path": r"/Users/harishkumar.prajapati/Documents/learning_personal/GRADE_WORK/SPRL_PART_2/Reinforcement_Learning_Algorithms/Final Model Files",
        "type": "causal",
    },
    {
        "name": "Qwen2.5-0.5B_Base",
        "path": "Qwen/Qwen2.5-0.5B-Instruct",
        "type": "causal",
    },
    {
        "name": "BART_Large_CNN",
        "path": "facebook/bart-large-cnn",
        "type": "seq2seq",
    },
    {
        "name": "T5_Small",
        "path": "t5-small",
        "type": "seq2seq",
    },
]

# ========= 2. DOMAIN LOADERS =========
def load_news_articles(limit=200):
    ds = load_dataset("abisee/cnn_dailymail", "3.0.0")["test"]
    return [
        {"id": f"cnn_{i}", "article": ex["article"], "ref": ex["highlights"]}
        for i, ex in enumerate(ds.select(range(limit)))
    ]


def load_scientific_papers(limit=200):
    ds = load_dataset(
        "scitldr",
        split=f"test[:{limit}]",
        trust_remote_code=True,
    )
    out = []
    for i, ex in enumerate(ds):
        # source can be a list of sentences -> join into one article string
        src = ex.get("source", "")
        if isinstance(src, list):
            article = " ".join(src)
        else:
            article = src

        # gold summary is in "target" (list of TL;DR sentences)
        ref = ex.get("target") or ""
        if isinstance(ref, list):
            ref = " ".join(ref)

        # skip if ref is empty
        if not ref.strip():
            continue

        out.append(
            {
                "id": f"scitldr_{i}",
                "article": article,
                "ref": ref,
            }
        )
        if len(out) >= limit:
            break

    return out


def load_business_reports(limit=200):
    ds = load_dataset("multi_news", split=f"test[:{limit}]")
    return [
        {"id": f"mn_{i}", "article": ex["document"], "ref": ex["summary"]}
        for i, ex in enumerate(ds)
    ]


def load_sports_articles(limit=200):
    ds = load_dataset("abisee/cnn_dailymail", "3.0.0")["test"]
    kws = ["match", "goal", "team", "season", "league", "coach", "player"]
    out = []
    for i, ex in enumerate(ds):
        art = ex["article"]
        if any(k in art.lower() for k in kws):
            out.append({"id": f"sport_{i}", "article": art, "ref": ex["highlights"]})
        if len(out) >= limit:
            break
    return out


def load_tech_articles(limit=200):
    """
    'Tech-like' domain: keyword-filtered CNN/DailyMail test articles.
    Reuses cnn_dailymail download (no huge extra dataset).
    """
    ds = load_dataset("abisee/cnn_dailymail", "3.0.0")["test"]
    kws = [
        " technology ", " software ", " hardware ", " device ", " smartphone ",
        " iphone ", " android ", " app ", " ai ", " artificial intelligence ",
        " startup ", " silicon valley ", " google ", " apple ", " microsoft ",
        " computer ", " internet ", " online ", " social media "
    ]
    out = []
    for i, ex in enumerate(ds):
        art_l = " " + ex["article"].lower() + " "
        if any(k in art_l for k in kws):
            out.append(
                {"id": f"tech_{i}", "article": ex["article"], "ref": ex["highlights"]}
            )
        if len(out) >= limit:
            break
    return out

domains = {
    "news": load_news_articles,
    "scientific": load_scientific_papers,
    "business": load_business_reports,
    "sports": load_sports_articles,
    "technology": load_tech_articles,
}

# ========= 3. LENGTH BUCKETS =========
length_categories = {
    "too_short": (0, 50),
    "short": (50, 80),
    "ideal": (80, 140),
    "long": (140, 200),
    "too_long": (200, float("inf")),
}


def length_bucket(word_count: int) -> str:
    for name, (lo, hi) in length_categories.items():
        if lo <= word_count < hi:
            return name
    return "unknown"


# ========= 4. EVAL REWARD FUNCTIONS =========
scorer_eval = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
sim_model_eval = SentenceTransformer(
    "all-MiniLM-L6-v2", device="cuda" if torch.cuda.is_available() else "cpu"
)


def eval_reward_rouge(preds, refs):
    scores = []
    for c, ref in zip(preds, refs):
        s = scorer_eval.score(ref, c)["rougeL"].fmeasure
        scores.append(min(s, 0.6))
    return scores


def eval_reward_cosine(preds, refs):
    comp_emb = sim_model_eval.encode(preds, convert_to_tensor=True)
    ref_emb = sim_model_eval.encode(refs, convert_to_tensor=True)
    cos = torch.nn.functional.cosine_similarity(comp_emb, ref_emb)
    return torch.clamp((cos + 1) / 2, max=0.9).tolist()


def eval_reward_word_length(preds):
    scores = []
    for c in preds:
        w = len(c.split())

        if w > 200:
            scores.append(-1.0 - 0.02 * (w - 200))
            continue
        if w < 50:
            scores.append(-0.6 - 0.02 * (50 - w))
            continue

        if 100 <= w <= 120:
            scores.append(0.6)
        elif 120 < w <= 160:
            scores.append(0.4)
        elif 80 <= w < 100:
            scores.append(0.3)
        else:
            scores.append(-0.01 * abs(w - 120))
    return scores


def eval_reward_completeness(preds):
    scores = []
    for c in preds:
        t = c.strip()
        scores.append(0.3 if (len(t) > 0 and t[-1] in ".!?") else -0.3)
    return scores


# ========= 5. ERROR ANALYSIS HEURISTICS =========
def categorize_errors(article, pred, ref):
    cats = []
    w = len(pred.split())
    if not pred.strip().endswith((".", "!", "?")):
        cats.append("incomplete_summaries")
    if w > 200:
        cats.append("too_verbose")

    emb = sim_model_eval.encode([pred, ref], convert_to_tensor=True)
    cos = torch.nn.functional.cosine_similarity(
        emb[0].unsqueeze(0), emb[1].unsqueeze(0)
    ).item()
    if cos < 0.25:
        cats.append("off_topic")

    toks = pred.lower().split()
    rep = sum(1 for i in range(1, len(toks)) if toks[i] == toks[i - 1]) / max(
        1, len(toks)
    )
    if rep > 0.02:
        cats.append("poor_coherence")

    return cats


# ========= 6. UNIFIED SUMMARIZER =========
class Summarizer:
    def __init__(self, name, path, model_type="causal"):
        self.name = name
        self.path = path
        self.model_type = model_type
        if model_type == "seq2seq":
            self.model = AutoModelForSeq2SeqLM.from_pretrained(path).to(device)
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                path, torch_dtype="auto"
            ).to(device)
        self.tok = AutoTokenizer.from_pretrained(path)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

    def summarize(self, article: str) -> str:
        if self.model_type == "seq2seq":
            text = article
            if "t5" in self.name.lower():
                text = "summarize: " + article
            inputs = self.tok(
                text, return_tensors="pt", truncation=True, max_length=768
            ).to(device)
            out = self.model.generate(
                **inputs,
                max_new_tokens=200,
                min_length=40,
                num_beams=2,  # deterministic beams
                no_repeat_ngram_size=3,
                pad_token_id=self.tok.eos_token_id,
            )
            return self.tok.decode(out[0], skip_special_tokens=True).strip()
        else:
            messages = [
                {
                    "role": "system",
                    "content": "You are a helpful assistant that summarizes given text.",
                },
                {"role": "user", "content": article},
            ]
            chat = self.tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.tok(
                chat, return_tensors="pt", truncation=True, max_length=1400
            ).to(device)
            out = self.model.generate(
                **inputs,
                max_new_tokens=200,
                do_sample=False,  # deterministic (no sampling)
                # temperature/top_p ignored when do_sample=False
                repetition_penalty=1.1,
                eos_token_id=self.tok.eos_token_id,
                pad_token_id=self.tok.eos_token_id,
            )
            comp = self.tok.decode(
                out[0][inputs.input_ids.shape[1] :], skip_special_tokens=True
            )
            comp = comp.split("<END>")[0].strip()
            return comp


# ========= 7. CORE EVAL LOOP =========
def eval_on_examples(summarizer: Summarizer, examples, limit=100):
    examples = examples[: min(limit, len(examples))]
    preds, refs, arts, ids, buckets = [], [], [], [], []
    total = len(examples)
    for idx, ex in enumerate(examples):
        if idx % 10 == 0:
            print(f"[{summarizer.name}] example {idx+1}/{total}")
        art = ex["article"]
        ref = ex["ref"]
        hyp = summarizer.summarize(art)
        preds.append(hyp)
        refs.append(ref)
        arts.append(art)
        ids.append(ex["id"])
        buckets.append(length_bucket(len(hyp.split())))

    r = eval_reward_rouge(preds, refs)
    c = eval_reward_cosine(preds, refs)
    wl = eval_reward_word_length(preds)
    comp = eval_reward_completeness(preds)

    error_counts = {
        "factual_errors": 0,
        "incomplete_summaries": 0,
        "too_verbose": 0,
        "off_topic": 0,
        "poor_coherence": 0,
    }
    for a, p, rf in zip(arts, preds, refs):
        cats = categorize_errors(a, p, rf)
        for k in error_counts.keys():
            if k in cats:
                error_counts[k] += 1

    n = len(preds)
    return {
        "n": n,
        "rouge_mean": float(sum(r) / n),
        "cosine_mean": float(sum(c) / n),
        "word_length_mean": float(sum(wl) / n),
        "completeness_mean": float(sum(comp) / n),
        "length_buckets": buckets,
        "error_counts": error_counts,
        "per_example": [
            {
                "id": i,
                "bucket": b,
                "pred": p,
                "ref": rf,
                "rouge": float(rr),
                "cosine": float(cc),
                "word_length_reward": float(ww),
                "completeness_reward": float(cp),
            }
            for i, b, p, rf, rr, cc, ww, cp in zip(
                ids, buckets, preds, refs, r, c, wl, comp
            )
        ],
    }


# ========= 8. REWARD COMBOS (FOR ABLATION) =========
reward_combinations = [
    ["rouge_only"],
    ["rouge", "similarity"],
    ["rouge", "similarity", "word_length"],
    ["all_rewards"],
    ["llm_judge_only"],
    ["qa_accuracy_only"],
]


# ========= 9. NEWS CACHE (BIG SPEEDUP) =========
def generate_news_cache(limit=100, regenerate_ft=False):
    news = load_news_articles(limit=limit)
    models = [Summarizer(m["name"], m["path"], m["type"]) for m in models_to_compare]
    cache = {}
    for m in models:
        cached = load_news_eval_for_model(m.name, limit)
        need_regen = regenerate_ft and "Qwen2.5-0.5B_FT_GRPO" in m.name
        if cached is not None and not need_regen:
            print(f"[NEWS CACHE] Loaded cached results for {m.name}")
            cache[m.name] = cached
            continue

        print(f"[NEWS CACHE] Generating results for {m.name}")
        res = eval_on_examples(m, news, limit=limit)
        save_news_eval_for_model(m.name, limit, res)
        cache[m.name] = res
    return models, cache

def _eval_model_on_nonnews_domains(model_cfg, limit: int):
    """
    Runs a single model on all non-news domains.
    Executed in a separate process (for parallelism).
    """
    summarizer = Summarizer(model_cfg["name"], model_cfg["path"], model_cfg["type"])
    results = {}
    for dname, loader in domains.items():
        if dname == "news":
            continue  # news already handled via cache
        exs = loader(limit=limit)
        print(f"[{summarizer.name}] Domain={dname}, examples={len(exs)}")
        res = eval_on_examples(summarizer, exs, limit=limit)
        results[dname] = res
    return model_cfg["name"], results

# ========= 10. EXPERIMENTS USING CACHE =========
def run_comparative_from_cache(news_cache):
    out = {}
    for mname, res in news_cache.items():
        out[mname] = res
        print(
            f"Comparative: {mname}\n"
            f"rouge={res['rouge_mean']:.3f} "
            f"cosine={res['cosine_mean']:.3f} "
            f"lenR={res['word_length_mean']:.3f}"
        )
    return out

def run_domain_adaptation_parallel(limit=100, news_cache=None, max_workers=2):
    """
    Domain adaptation across all domains:
      - 'news' taken from news_cache (no recompute).
      - other domains run in parallel across models (one process per model).
    Returns: results[domain_name][model_name] = eval_result_dict
    """
    if max_workers is None:
        max_workers = min(len(models_to_compare), os.cpu_count() or 1)
    print(f"Using max_workers={max_workers} for parallel eval")

    # Initialize structure: domains -> model_name -> result
    results = {dname: {} for dname in domains.keys()}

    # Fill news from cache if provided
    if news_cache is not None:
        for mname, res in news_cache.items():
            results["news"][mname] = res

    # Parallel over models for non-news domains
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_eval_model_on_nonnews_domains, m_cfg, limit): m_cfg["name"]
            for m_cfg in models_to_compare
        }
        for fut in as_completed(futures):
            mname = futures[fut]
            mname_ret, per_domain = fut.result()
            assert mname == mname_ret
            for dname, res in per_domain.items():
                results[dname][mname] = res

    return results

def run_domain_adaptation(limit=100, models=None):
    if models is None:
        models = [Summarizer(m["name"], m["path"], m["type"]) for m in models_to_compare]
    results = {}
    for dname, loader in domains.items():
        print(f"\nDomain: {dname}")
        exs = loader(limit=limit)
        results[dname] = {}
        for m in models:
            print(f"  {m.name}")
            res = eval_on_examples(m, exs, limit=limit)
            results[dname][m.name] = res
            print(
                f"    rouge={res['rouge_mean']:.3f} "
                f"cosine={res['cosine_mean']:.3f}"
            )
    return results


def run_length_sensitivity_from_cache(news_cache):
    results = {mname: {k: [] for k in length_categories.keys()} for mname in news_cache}
    for mname, res in news_cache.items():
        for ex in res["per_example"]:
            b = ex["bucket"]
            if b in results[mname]:
                results[mname][b].append(ex["rouge"])
    agg = {}
    for mname, buckets in results.items():
        agg[mname] = {}
        for b, vals in buckets.items():
            agg[mname][b] = None if not vals else float(sum(vals) / len(vals))
    return agg


def run_reward_ablation_from_cache(news_cache):
    results = {}
    for mname, base in news_cache.items():
        r = [ex["rouge"] for ex in base["per_example"]]
        c = [ex["cosine"] for ex in base["per_example"]]
        wl = [ex["word_length_reward"] for ex in base["per_example"]]
        comp = [ex["completeness_reward"] for ex in base["per_example"]]
        combos = {}
        for combo in reward_combinations:
            key = "+".join(combo)
            if combo == ["rouge_only"]:
                vals = r
            elif combo == ["rouge", "similarity"]:
                vals = [x + y for x, y in zip(r, c)]
            elif combo == ["rouge", "similarity", "word_length"]:
                vals = [x + y + z for x, y, z in zip(r, c, wl)]
            elif combo == ["all_rewards"]:
                vals = [x + y + z + t for x, y, z, t in zip(r, c, wl, comp)]
            else:
                vals = []
            combos[key] = None if not vals else float(sum(vals) / len(vals))
        results[mname] = combos
    return results


def run_error_analysis_from_cache(news_cache):
    results = {}
    for mname, res in news_cache.items():
        results[mname] = res["error_counts"]
        print(f"{mname}: {results[mname]}")
    return results


# ========= 11. RUN ALL & SAVE =========
def run_all_evals(limit=100, regenerate_ft=False):
    print("Building models and caching news summaries...")
    models, news_cache = generate_news_cache(limit=limit, regenerate_ft=regenerate_ft)

    print("\nRunning comparative (news, cached)...")
    comp = run_comparative_from_cache(news_cache)

    print("\nRunning length sensitivity (news, cached)...")
    length_res = run_length_sensitivity_from_cache(news_cache)

    print("\nRunning reward ablation (news, cached)...")
    abl = run_reward_ablation_from_cache(news_cache)

    print("\nRunning domain adaptation (parallel, non-news)...")
    dom = run_domain_adaptation_parallel(limit=limit, news_cache=news_cache)

    print("\nRunning error analysis (news, cached)...")
    err = run_error_analysis_from_cache(news_cache)

    all_results = {
        "comparative": comp,
        "domain_adaptation": dom,
        "length_sensitivity": length_res,
        "reward_ablation": abl,
        "error_analysis": err,
    }
    with open("article_summarization_eval_results_final.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("\nSaved to article_summarization_eval_results_final.json")
    return all_results


if __name__ == "__main__":
    all_eval_results = run_all_evals(limit=200, regenerate_ft=False)