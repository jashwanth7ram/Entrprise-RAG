from langgraph.graph import END, START, StateGraph

from app.services.extraction import extract_records
from app.services.nodes import (
    build_chunks,
    build_embeddings,
    check_extracted_text,
    extract_docx,
    extract_pages,
    route_document,
)
from app.services.state import EmbeddingOptions, ProcessingState

workflow = StateGraph(ProcessingState, context_schema=EmbeddingOptions)
workflow.add_node("extract_records", extract_records)
workflow.add_edge("extract_records", "extract_chunks")
workflow.add_node("extract_pages", extract_pages)
workflow.add_node("extract_docx", extract_docx)
workflow.add_node("extracted_text", check_extracted_text)
workflow.add_node("extract_chunks", build_chunks)
workflow.add_node("build_embeddings", build_embeddings)
workflow.add_conditional_edges(START, route_document)
workflow.add_edge("extract_pages", "extracted_text")
workflow.add_edge("extracted_text", "extract_chunks")
workflow.add_edge("extract_docx", "extract_chunks")
workflow.add_edge("extract_chunks", "build_embeddings")
workflow.add_edge("build_embeddings", END)
pdf_graph = workflow.compile()
