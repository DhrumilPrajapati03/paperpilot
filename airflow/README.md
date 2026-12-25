# Ingestion pipeline

`dags/arxiv_paper_ingestion.py` fetches new arXiv papers on a schedule, parses their PDFs with Docling,
stores them in PostgreSQL, and indexes the chunks and embeddings in OpenSearch.

The Airflow UI runs at http://localhost:8080. The generated login is in
`simple_auth_manager_passwords.json.generated` inside the container's Airflow home.
