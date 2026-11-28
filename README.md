# HS AI Online Chatbot — mini Star (870 MB GGUF)

An enterprise-grade, responsive AI chatbot powered by the **mini Star 1.7B** GGUF model, designed for **100% free deployment** on **Streamlit Community Cloud** using CPU-only inference via `llama-cpp-python` and free model storage on **Hugging Face Hub**.

---

## Architecture & Technology Stack

- **Model:** `MiniStar-Q3_K_S.gguf` (1.7B Parameters, 827 MB, 4.00 BPW)
- **Model Storage:** Hugging Face Hub (`25it038-beep/MINI-STAR`)
- **Application Frontend:** Streamlit (Custom Obsidian Black & Champagne Gold UI)
- **Inference Engine:** `llama-cpp-python` (CPU-only, multi-threaded)
- **Hosting Platform:** Streamlit Community Cloud (Free Tier, ₹0/month)
- **Source Repository:** GitHub (`https://github.com/25it038-beep/MINI-STAR.git`)

---

## Directory Structure

```text
hs-ai-online/
├── app.py                # Main Streamlit UI and execution loop
├── config.py             # Configuration, secrets handling, and resource limits
├── model_loader.py       # Hugging Face download, SHA-256 verification, GGUF reader
├── inference.py          # llama-cpp-python CPU streaming engine & thread lock
├── conversation.py       # Context-window management and history sliding window
├── diagnostics.py        # System RAM and CPU telemetry monitoring
├── requirements.txt      # Python dependencies
├── packages.txt          # Linux system dependencies (cmake, build-essential)
├── .gitignore            # Git exclusion rules (strictly ignores .gguf and secrets)
├── README.md             # Project documentation and deployment instructions
└── tests/                # Automated test suite (15 test areas)
    ├── test_config.py
    ├── test_model_loader.py
    ├── test_conversation.py
    └── test_inference.py
```

---

## Free Cloud Deployment Guide (Streamlit + Hugging Face)

### Step 1: Upload GGUF to Hugging Face Hub (Free Storage)

1. Sign in to [Hugging Face](https://huggingface.co).
2. Create a new model repository:
   - Repository Name: `MINI-STAR`
   - Owner: Your username (e.g., `25it038-beep`)
   - Visibility: **Public** (or **Private** with access token)
3. Upload `MiniStar-Q3_K_S.gguf` (867 MB) into the repository.
4. Note the exact repository ID (`<your-username>/MINI-STAR`).

### Step 2: Push Source Code to GitHub

```bash
git init
git add .
git commit -m "Deploy HS AI Solutions mini Star chatbot"
git branch -M main
git remote add origin https://github.com/25it038-beep/MINI-STAR.git
git push -u origin main
```

*(Note: `.gitignore` automatically prevents model binaries or secret files from being pushed).*

### Step 3: Deploy on Streamlit Community Cloud

1. Sign in to [share.streamlit.io](https://share.streamlit.io/) with your GitHub account.
2. Click **New app**.
3. Select your repository: `25it038-beep/MINI-STAR`.
4. Branch: `main`.
5. Main file path: `app.py`.
6. Click **Advanced settings** -> **Secrets** and enter:
   ```toml
   HF_REPO_ID = "25it038-beep/MINI-STAR"
   HF_FILENAME = "MiniStar-Q3_K_S.gguf"
   EXPECTED_SHA256 = "455a4893cfbb83b559c7e60f9177dad257b39862bab3474b9384d782c766ccba"
   # If using a private Hugging Face repository:
   # HF_TOKEN = "hf_your_token_here"
   ```
7. Click **Deploy!**

---

## Resource Optimization & Telemetry

Tested on Free Tier Cloud CPU:
- **Peak Process RAM:** ~1,038 MB (fits within free container limits)
- **First Token Latency:** 0.33 seconds
- **Generation Speed:** ~19.4 tokens/second on 2 CPU threads
- **Recurring Hosting Cost:** ₹0 / month

---

## License

Developed by **HS AI Solutions**  
Creator: **Harshan Seliyan**
