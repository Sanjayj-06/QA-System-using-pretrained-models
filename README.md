# Question Answering System Using Pretrained Models

This project demonstrates an **extractive QA system** on a campus-policy corpus using a pretrained Hugging Face model.

## What is implemented
- Pretrained QA model (`deepset/roberta-base-squad2`)
- BERT-style span prediction workflow (start/end answer positions)
- Local corpus (`data/campus_policies.txt`)
- FastAPI backend serving QA and explanation endpoints
- Custom React frontend showing input-to-output QA flow
- Demo queries for presentation

## Project structure
- `qa_engine.py`: QA logic with Hugging Face pipeline
- `backend/api.py`: FastAPI server
- `frontend/`: React (Vite) frontend
- `data/campus_policies.txt`: corpus text
- `requirements.txt`: dependencies

## Setup
1. Open terminal in project folder.
2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Start backend API:
   ```bash
   uvicorn backend.api:app --reload --port 8000
   ```
4. In a new terminal, start frontend:
   ```bash
   cd frontend
   npm install
   npm run dev
   ```
5. Open `http://localhost:5173`.

## API endpoints
- `GET /health`
- `GET /demo-queries`
- `GET /context`
- `POST /context` (set custom corpus)
- `POST /ask` (question + top_k, returns answer, score, span, top token candidates)

## Demo questions
- What is the minimum attendance required for exams?
- How many books can a student borrow from the library?
- What is the hostel in-time on weekends?
- What is the fine for late library returns?
- What CGPA is needed for a merit scholarship?

## Logic behind QA (short)
1. The question and context are tokenized together.
2. The transformer encoder builds contextual token embeddings.
3. QA heads predict probabilities for `start` and `end` token indices.
4. The best span is decoded as the final answer.
5. Backend returns answer text, confidence score, span positions, and top token probabilities.
6. React frontend visualizes each step from input to extracted output span.

## Notes
- This is **extractive QA**: answers are extracted from the context text, not generated from scratch.
- For larger corpora, add a retrieval step (e.g., BM25 or embeddings) before QA.
