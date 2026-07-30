# Local Hybrid RAG

[![CI](https://github.com/Bocoum1/Retrieval-Augmented-Generation/actions/workflows/ci.yml/badge.svg)](https://github.com/Bocoum1/Retrieval-Augmented-Generation/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-0f4c5c)
![Ollama](https://img.shields.io/badge/LLM-Ollama-cb6d51)

Une application RAG locale et transparente pour interroger des documents PDF, DOCX
et TXT. Le pipeline combine recherche vectorielle, BM25, Reciprocal Rank Fusion,
reranking par cross-encoder et génération avec Ollama.

Le projet privilégie la compréhension et la fiabilité : les étapes du pipeline sont
séparées, les passages retrouvés restent inspectables et les réponses renvoient vers
les fichiers et pages effectivement cités.

## Fonctionnalités

- Import de plusieurs documents PDF, DOCX et TXT.
- Extraction du texte, des pages PDF et des tableaux DOCX.
- Découpage avec recouvrement sans couper les mots.
- Embeddings Sentence Transformers et index vectoriel FAISS.
- Recherche lexicale BM25 avec tokenisation normalisée.
- Fusion des classements par Reciprocal Rank Fusion.
- Reranking des candidats avec un cross-encoder.
- Génération locale et déterministe via Ollama.
- Citations filtrées selon les références réellement présentes dans la réponse.
- Diagnostic des passages, scores de fusion et scores de reranking.
- Historique conversationnel borné et isolation des réglages par session.
- Limitation de la taille des fichiers et messages d'erreur Ollama explicites.

## Architecture

```mermaid
flowchart LR
    A[PDF / DOCX / TXT] --> B[Extraction]
    B --> C[Chunking]
    C --> D[Embeddings + FAISS]
    C --> E[BM25]
    D --> F[Reciprocal Rank Fusion]
    E --> F
    F --> G[Cross-encoder reranking]
    G --> H[Contexte cité]
    H --> I[Ollama]
    I --> J[Réponse + sources]
```

```text
.
├── app.py                    # Interface Streamlit
├── rag/
│   ├── bm25.py               # Recherche lexicale
│   ├── chunking.py           # Segmentation avec recouvrement
│   ├── config.py             # Configuration et variables d'environnement
│   ├── embeddings.py         # Embeddings et cross-encoder
│   ├── generator.py          # Client Ollama et gestion des erreurs
│   ├── loaders.py            # Extraction PDF, DOCX et TXT
│   ├── memory.py             # Historique conversationnel borné
│   ├── pipeline.py           # Orchestration du pipeline RAG
│   ├── prompting.py          # Contexte, prompt et citations
│   ├── reranker.py           # Reranking des passages
│   ├── retriever.py          # Recherche hybride et fusion
│   ├── schemas.py            # Modèles de données
│   └── vector_store.py       # Index FAISS
├── tests/                    # Tests unitaires rapides
├── .github/workflows/ci.yml # Lint et tests à chaque push
├── .env.example              # Exemple de configuration
└── pyproject.toml            # Dépendances et outillage Python
```

## Installation

Prérequis :

- Python 3.10 ou plus récent ;
- [Ollama](https://ollama.com/) installé localement.

Créer l'environnement et installer le projet :

```bash
git clone https://github.com/Bocoum1/Retrieval-Augmented-Generation.git
cd Retrieval-Augmented-Generation
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Préparer le modèle local :

```bash
ollama pull phi3
ollama serve
```

Dans un autre terminal, lancer l'interface :

```bash
source .venv/bin/activate
streamlit run app.py
```

Les modèles d'embedding et de reranking sont téléchargés lors de leur première
utilisation, puis conservés dans le cache local de Hugging Face.

## Configuration

Les valeurs par défaut fonctionnent sans fichier de configuration. Pour les adapter :

```bash
cp .env.example .env
```

Les variables principales permettent de choisir les modèles, l'URL Ollama, la taille
des chunks, les valeurs `top-k`, la taille du contexte, la mémoire conversationnelle
et la taille maximale des uploads. Les réglages de recherche les plus courants sont
également disponibles dans la barre latérale de l'application.

## Qualité

Installer les outils de développement puis lancer les contrôles :

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

La suite couvre actuellement le chunking, la mémoire bornée, la construction du
contexte, le filtrage des citations, la fusion des classements, le retrieval hybride
et le reranking. La CI GitHub exécute automatiquement le lint et les tests sur chaque
push et chaque pull request vers `main`.

## Limites et prochaines étapes

Cette version est un socle local-first solide, mais pas encore un service RAG
multi-utilisateur de production. Les prochains paliers sont :

- construire un jeu d'évaluation versionné et mesurer `Hit@k`, MRR et fidélité ;
- ajouter la reformulation des questions de suivi avant le retrieval ;
- persister et versionner les index documentaires ;
- ajouter le streaming des réponses dans l'interface ;
- conteneuriser l'application et Ollama ;
- intégrer observabilité, authentification et ingestion asynchrone.
