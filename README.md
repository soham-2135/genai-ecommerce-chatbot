# E-commerce Chatbot v2

A React chat interface backed by FastAPI. The chatbot answers store-policy questions using FAQ retrieval and routes product searches, recommendations, and analytics requests to their respective services.

[Live app](https://genai-ecommerce-chatbot-v2.vercel.app/)

## Run locally

From `app/`, copy `.env.example` to `.env` and set `GROQ_API_KEY` and `GROQ_MODEL`. Start FastAPI with Docker.

```sh
docker build -t ecommerce-chatbot-v2 .
docker run --rm --env-file .env -p 8000:8000 -v ecommerce-v2-data:/data ecommerce-chatbot-v2
```

From `app/frontend/`, copy `.env.example` to `.env` and start Vite.

```sh
npm ci
npm run dev -- --host localhost --port 5173 --strictPort
```

Open `http://localhost:5173`. The API health check is at `http://localhost:8000/health`.

## Deployment

For a Git-based Vercel deployment, set the root directory to `app/frontend/` and `VITE_API_URL` to `/api`. The Vercel configuration forwards `/api/chat` to the Railway backend. If you deploy a new Railway service, update the rewrite destination in `app/frontend/vercel.json`.

Use `app/` as the Railway build root. The API listens on port `8000` and uses a persistent volume at `/data`. Configure the Groq variables as service settings. The first start copies the sample database to the volume and indexes the FAQ data with MiniLM.

The sample database contains the product catalog and synthetic customer, order, and click data. Its conversation tables start empty.
