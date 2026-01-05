import ollama, sys

EMBEDDING_MODEL = "nomic-embed-text"
LANGUAGE_MODEL = "llama3.2:1b"
VECTOR_DB = []

def load_dataset(path="cat-facts.txt"):
    print("=" * 50, "\nDATA LOADING\n", "=" * 50, sep="")
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = [line.strip() for line in f if line.strip()]
        print(f"✓ Loaded {len(data)} lines")
        if not data: print("✗ ERROR: Dataset is empty!"); sys.exit(1)
        print(f"Sample line: {data[0][:100]}...")
        return data
    except FileNotFoundError:
        print(f"✗ ERROR: {path} not found!"); sys.exit(1)
    except Exception as e:
        print(f"✗ ERROR: {e}"); sys.exit(1)

def check_models():
    print("\n" + "=" * 50, "\nMODEL CHECK\n", "=" * 50, sep="")
    try:
        models = ollama.list()
        model_names = [m["name"] for m in models.get("models", [])]
        print(f"Installed models: {model_names}")
        if EMBEDDING_MODEL not in str(model_names):
            print(f"✗ WARNING: {EMBEDDING_MODEL} not found!\n  Run: ollama pull {EMBEDDING_MODEL}")
    except Exception as e:
        print(f"✗ Model check error: {e}")

def get_embedding(text: str):
    """Embedding function with error handling (logic unchanged)."""
    try:
        r = ollama.embed(model=EMBEDDING_MODEL, input=text)
        if "embeddings" in r: return r["embeddings"][0]
        if "embedding" in r: return r["embedding"]
        raise ValueError(f"Unexpected response format: {list(r.keys())}")
    except Exception as e:
        print("\n✗ get_embedding ERROR:")
        print(f"  Text: {text[:50]}...")
        print(f"  Error: {e}")
        raise

def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb + 1e-12)

def build_vector_db(dataset):
    print("\n" + "=" * 50, "\nBUILDING VECTOR DATABASE\n", "=" * 50, sep="")
    success_count = error_count = 0

    for i, chunk in enumerate(dataset, 1):
        try:
            if i <= 3 or i % 10 == 0:
                print(f"\n[{i}/{len(dataset)}] Processing: {chunk[:60]}...")

            emb = get_embedding(chunk)
            if i == 1: print(f"  ✓ First embedding dimension: {len(emb)}")

            VECTOR_DB.append((chunk, emb)); success_count += 1

            if i % 50 == 0 or i == len(dataset):
                print(f"\n{'='*50}\n✓ Indexing Progress: {i}/{len(dataset)}")
                print(f"  Success: {success_count}, Errors: {error_count}\n{'='*50}")

        except KeyboardInterrupt:
            print("\n\n✗ Stopped by user!"); sys.exit(0)
        except Exception as e:
            error_count += 1
            print(f"\n✗ ERROR (line {i}):\n  Chunk: {chunk}\n  Error: {e}\n  Continuing...\n")
            continue

    print(f"\n\n{'='*50}\nINDEXING COMPLETED\n{'='*50}")
    print(f"Total: {len(dataset)}\nSuccess: {success_count}\nErrors: {error_count}\nDB size: {len(VECTOR_DB)}")

    if not VECTOR_DB:
        print("\n✗ CRITICAL ERROR: No data could be indexed!"); sys.exit(1)

def retrieve(query, top_n=3):
    q_emb = get_embedding(query)
    sims = [(chunk, cosine_similarity(q_emb, emb)) for chunk, emb in VECTOR_DB]
    sims.sort(key=lambda x: x[1], reverse=True)
    return sims[:top_n]

def chat_loop():
    print("\n" + "=" * 50, "\nCHATBOT READY - Ask your question!\n", "=" * 50, sep="")
    while True:
        try:
            input_query = input("\n💬 Question (type 'exit' to quit): ").strip()
            if input_query.lower() in ("exit", "quit"):
                print("See you! 👋"); break
            if not input_query: continue

            retrieved = retrieve(input_query, top_n=3)

            print("\n📚 Retrieved context:")
            for chunk, sim in retrieved:
                print(f"  • (similarity: {sim:.3f}) {chunk}")

            best_sim = retrieved[0][1] if retrieved else 0.0
            context_lines = "\n".join([f"- {c}" for c, _ in retrieved])

            if best_sim < 0.15:
                print("\n🤖 Answer: This information is not in the document, I don't know.")
                continue

            system_prompt = f"""You are a helpful assistant answering questions about cats.

INSTRUCTIONS:
1) Use the context provided below to answer the question.
2) If the context clearly contains the answer, provide it confidently.
3) Only say "I don't know" if the context has NO relevant information.
4) Keep your answer concise and direct.
5) After your answer, cite which line you used.
CONTEXT:
{context_lines}
"""

            stream = ollama.chat(
                model=LANGUAGE_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": input_query},
                ],
                stream=True,
            )

            print("\n🤖 Answer: ", end="")
            for part in stream:
                print(part["message"]["content"], end="", flush=True)
            print("\n")

        except KeyboardInterrupt:
            print("\n\nSee you! 👋"); break
        except Exception as e:
            print(f"\n✗ Chatbot error: {e}")
            continue

if __name__ == "__main__":
    dataset = load_dataset()
    check_models()
    build_vector_db(dataset)
    chat_loop()
