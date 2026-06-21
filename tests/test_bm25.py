from src.data_loader import Document
from src.retrievers.bm25 import BM25Retriever


def test_bm25_returns_matching_document_first():
    docs = [
        Document(article_id="domain", title="Domains", text="Connect a custom domain using nameservers."),
        Document(article_id="billing", title="Billing", text="Update invoices and payment methods."),
        Document(article_id="stores", title="Stores", text="Manage products and shipping regions."),
    ]
    retriever = BM25Retriever(docs)

    results = retriever.search("How do I configure nameservers?", top_k=2)

    assert results[0].article_id == "domain"
    assert results[0].rank == 1
