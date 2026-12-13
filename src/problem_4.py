import os
import re
import time
import json
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer

IN_DOMAIN_QUERY = (
    "What is the clinical cardiovascular efficacy and safety evidence for GLP-1 receptor agonist "
    "therapies in reducing major adverse cardiovascular events and heart failure outcomes?"
)
PUBMED_SEARCH_TERM = (
    '("GLP-1"[Title/Abstract] OR "glucagon-like peptide-1"[Title/Abstract]) AND '
    '("cardiovascular"[Title/Abstract] OR "heart failure"[Title/Abstract]) AND hasabstract[text]'
)
RELEVANT_KEYWORDS = ['cardiovascular', 'glp-1', 'mortality', 'heart']

OUT_OF_DOMAIN_QUERY = (
    "How do tectonic plate subduction zones trigger deep-focus earthquakes and volcanic island arcs?"
)

TARGET_NUM_ARTICLES = 100
MODEL_NAME = 'all-MiniLM-L6-v2'


def resolve_paths():
    cwd = os.getcwd()
    base_dir = os.path.dirname(cwd) if os.path.basename(cwd) == 'src' else cwd

    src_dir = os.path.join(base_dir, 'src')
    figures_dir = os.path.join(base_dir, 'results', 'figures')
    tables_dir = os.path.join(base_dir, 'results', 'tables')

    for d in [src_dir, figures_dir, tables_dir]:
        os.makedirs(d, exist_ok=True)

    return base_dir, figures_dir, tables_dir


def fetch_pubmed_articles(search_term: str, target_count: int = 100) -> pd.DataFrame:
    """Queries NCBI PubMed E-utilities (esearch + efetch) to retrieve `target_count` articles with abstracts & PMIDs."""
    retmax = target_count + 40
    esearch_params = urllib.parse.urlencode({
        'db': 'pubmed',
        'term': search_term,
        'retmax': retmax,
        'sort': 'relevance',
        'retmode': 'json',
    })
    esearch_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?{esearch_params}"
    print(f"Querying PubMed ESearch for up to {retmax} candidate PMIDs...", flush=True)

    with urllib.request.urlopen(esearch_url, timeout=30) as resp:
        search_data = json.loads(resp.read().decode('utf-8'))

    pmids = search_data['esearchresult']['idlist']
    print(f"Retrieved {len(pmids)} candidate PMIDs. Fetching XML records via EFetch...", flush=True)
    time.sleep(0.4)

    efetch_params = urllib.parse.urlencode({
        'db': 'pubmed',
        'id': ','.join(pmids),
        'retmode': 'xml',
    })
    efetch_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?{efetch_params}"
    with urllib.request.urlopen(efetch_url, timeout=60) as resp:
        xml_bytes = resp.read()

    root = ET.fromstring(xml_bytes)
    articles = []

    for article_el in root.findall('.//PubmedArticle'):
        pmid_el = article_el.find('.//MedlineCitation/PMID')
        title_el = article_el.find('.//Article/ArticleTitle')
        journal_el = article_el.find('.//Article/Journal/Title')
        year_el = article_el.find('.//Article/Journal/JournalIssue/PubDate/Year')
        if year_el is None:
            year_el = article_el.find('.//Article/Journal/JournalIssue/PubDate/MedlineDate')

        abstract_parts = []
        for abs_el in article_el.findall('.//Article/Abstract/AbstractText'):
            txt = ''.join(abs_el.itertext()).strip()
            if txt:
                label = abs_el.attrib.get('Label', '').strip()
                abstract_parts.append(f"{label}: {txt}" if label else txt)

        full_abstract = ' '.join(abstract_parts).strip()
        if pmid_el is not None and full_abstract:
            title_txt = ''.join(title_el.itertext()).strip() if title_el is not None else 'Untitled'
            journal_txt = ''.join(journal_el.itertext()).strip() if journal_el is not None else 'Unknown Journal'
            year_txt = ''.join(year_el.itertext()).strip()[:4] if year_el is not None else 'N/A'

            articles.append({
                'Rank_Fetched': len(articles) + 1,
                'PMID': pmid_el.text.strip(),
                'Year': year_txt,
                'Journal': journal_txt,
                'Title': title_txt,
                'Abstract': full_abstract,
            })

        if len(articles) >= target_count:
            break

    return pd.DataFrame(articles)


def split_into_sentences(text: str) -> list[str]:
    """Splits an abstract into clean individual sentences while preserving decimal numbers."""
    protected = re.sub(r'(\d)\.(\d)', r'\1<DOT>\2', text)
    raw_sents = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9])', protected)
    sentences = [s.replace('<DOT>', '.').strip() for s in raw_sents if len(s.strip()) > 15]
    return sentences


def local_generative_summarizer(
    doc_row: pd.Series,
    query_emb: np.ndarray,
    embed_model: SentenceTransformer,
    keywords: list[str],
    top_k_sents: int = 3,
):
    """Parses abstract into sentences, filters for the 4 keywords, and extracts top 3 informative sentences."""
    sentences = split_into_sentences(doc_row['Abstract'])
    matched_records = []

    for s_idx, sent in enumerate(sentences):
        sent_lower = sent.lower()
        hits = [kw for kw in keywords if kw.lower() in sent_lower]
        if len(hits) > 0:
            sent_emb = embed_model.encode([sent], normalize_embeddings=True)[0]
            sem_sim = float(np.dot(query_emb, sent_emb))
            info_score = sem_sim + 0.05 * len(hits)
            matched_records.append({
                'Sentence_Index': s_idx + 1,
                'Matched_Keywords': ', '.join(hits),
                'Keyword_Hit_Count': len(hits),
                'Semantic_Similarity': round(sem_sim, 4),
                'Informativeness_Score': round(info_score, 4),
                'Sentence': sent,
            })

    if not matched_records and sentences:
        sent_embs = embed_model.encode(sentences, normalize_embeddings=True)
        sims = sent_embs @ query_emb
        for s_idx, (sent, sim) in enumerate(zip(sentences, sims)):
            matched_records.append({
                'Sentence_Index': s_idx + 1,
                'Matched_Keywords': 'None (semantic fallback)',
                'Keyword_Hit_Count': 0,
                'Semantic_Similarity': round(float(sim), 4),
                'Informativeness_Score': round(float(sim), 4),
                'Sentence': sent,
            })

    ranked_df = pd.DataFrame(matched_records).sort_values(
        by=['Informativeness_Score', 'Keyword_Hit_Count'], ascending=False
    )
    top_df = ranked_df.head(top_k_sents).sort_values(by='Sentence_Index')
    return len(sentences), len(matched_records), top_df


def main():
    print("Starting Problem 4: PubMed Retriever-Augmented Generation (RAG)...", flush=True)
    _, figures_dir, tables_dir = resolve_paths()

    # =========================================================================
    # 4(a): Query PubMed and fetch 100 journal articles with abstracts & PMIDs
    # =========================================================================
    corpus_csv_path = os.path.join(tables_dir, 'problem_4a_pubmed_100_articles.csv')
    articles_df = fetch_pubmed_articles(PUBMED_SEARCH_TERM, target_count=TARGET_NUM_ARTICLES)
    articles_df.to_csv(corpus_csv_path, index=False)

    print(f"\n=== Problem 4(a): Retrieved {len(articles_df)} PubMed Articles with Abstracts ===", flush=True)
    print(f"Saved full 100-article corpus to: {corpus_csv_path}", flush=True)
    print(articles_df[['Rank_Fetched', 'PMID', 'Year', 'Journal', 'Title']].head(10).to_string(index=False), flush=True)

    # =========================================================================
    # 4(b): Build in-memory vector store via 'all-MiniLM-L6-v2'
    # =========================================================================
    print(f"\n=== Problem 4(b): Building In-Memory Vector Store ({MODEL_NAME}) ===", flush=True)
    embed_model = SentenceTransformer(MODEL_NAME)
    abstracts_list = articles_df['Abstract'].tolist()
    doc_embeddings = embed_model.encode(abstracts_list, normalize_embeddings=True, show_progress_bar=False)
    print(f"Vector store matrix shape: {doc_embeddings.shape} (L2-normalized float32 embeddings)", flush=True)

    # =========================================================================
    # 4(c): Cosine similarity retrieval + sentence-level local summarization
    # =========================================================================
    print("\n=== Problem 4(c): In-Domain RAG Retrieval & Local Summarization ===", flush=True)
    print(f"Scientific Question: {IN_DOMAIN_QUERY}", flush=True)
    print(f"Four Filter Keywords: {RELEVANT_KEYWORDS}", flush=True)

    in_query_emb = embed_model.encode([IN_DOMAIN_QUERY], normalize_embeddings=True)[0]
    in_cos_sims = doc_embeddings @ in_query_emb

    articles_df['InDomain_Cosine_Sim'] = in_cos_sims
    top2_in_idx = np.argsort(in_cos_sims)[::-1][:2]
    top2_in_df = articles_df.iloc[top2_in_idx].copy()

    top2_in_summary_rows = []
    extracted_sentences_rows = []
    synthesized_paragraphs = []

    for rank_i, (_, row) in enumerate(top2_in_df.iterrows(), start=1):
        total_sents, filtered_sents, top_sents_df = local_generative_summarizer(
            doc_row=row,
            query_emb=in_query_emb,
            embed_model=embed_model,
            keywords=RELEVANT_KEYWORDS,
            top_k_sents=3,
        )
        top2_in_summary_rows.append({
            'Rank': rank_i,
            'PMID': row['PMID'],
            'Year': row['Year'],
            'Journal': row['Journal'],
            'Title': row['Title'],
            'Cosine_Similarity': round(float(row['InDomain_Cosine_Sim']), 4),
            'Total_Sentences': total_sents,
            'Keyword_Filtered_Sentences': filtered_sents,
            'Extracted_Sentences': len(top_sents_df),
        })

        doc_bullets = []
        for _, s_row in top_sents_df.iterrows():
            extracted_sentences_rows.append({
                'Doc_Rank': rank_i,
                'PMID': row['PMID'],
                'Sentence_Index': int(s_row['Sentence_Index']),
                'Matched_Keywords': s_row['Matched_Keywords'],
                'Semantic_Similarity': s_row['Semantic_Similarity'],
                'Extracted_Sentence': s_row['Sentence'],
            })
            doc_bullets.append(s_row['Sentence'])

        synthesized_paragraphs.append(
            f"According to {row['Journal']} ({row['Year']}, PMID: {row['PMID']}; cosine similarity = "
            f"{row['InDomain_Cosine_Sim']:.4f}), {' '.join(doc_bullets)}"
        )

    top2_in_table = pd.DataFrame(top2_in_summary_rows)
    top2_in_table.to_csv(os.path.join(tables_dir, 'problem_4c_top2_articles.csv'), index=False)

    extracted_sents_table = pd.DataFrame(extracted_sentences_rows)
    extracted_sents_table.to_csv(os.path.join(tables_dir, 'problem_4c_extracted_sentences.csv'), index=False)

    print("\nTop 2 Matching PubMed Articles (In-Domain Query):")
    print(top2_in_table.to_string(index=False))

    print("\nExtracted Informative Sentences (Filtered by 4 Keywords, Top 3 per Document):")
    for _, r in extracted_sents_table.iterrows():
        print(
            f"  [Rank {r['Doc_Rank']} | PMID {r['PMID']} | Sent #{r['Sentence_Index']} | "
            f"Keywords: {r['Matched_Keywords']} | Sim: {r['Semantic_Similarity']:.4f}] {r['Extracted_Sentence']}"
        )

    final_rag_summary = "\n\n".join(synthesized_paragraphs)
    print("\n--- Synthesized Evidence-Based RAG Summary ---")
    print(final_rag_summary)

    # =========================================================================
    # 4(d): Out-of-domain irrelevant query evaluation
    # =========================================================================
    print("\n=== Problem 4(d): Out-of-Domain Irrelevant Query Evaluation ===", flush=True)
    print(f"Out-of-Domain Query: {OUT_OF_DOMAIN_QUERY}", flush=True)

    ood_query_emb = embed_model.encode([OUT_OF_DOMAIN_QUERY], normalize_embeddings=True)[0]
    ood_cos_sims = doc_embeddings @ ood_query_emb
    articles_df['OOD_Cosine_Sim'] = ood_cos_sims

    top2_ood_idx = np.argsort(ood_cos_sims)[::-1][:2]
    top2_ood_df = articles_df.iloc[top2_ood_idx].copy()

    ood_rows = []
    for rank_i, (_, row) in enumerate(top2_ood_df.iterrows(), start=1):
        ood_rows.append({
            'Rank': rank_i,
            'PMID': row['PMID'],
            'Year': row['Year'],
            'Journal': row['Journal'],
            'Title': row['Title'],
            'OOD_Cosine_Similarity': round(float(row['OOD_Cosine_Sim']), 4),
            'InDomain_Cosine_Similarity': round(float(row['InDomain_Cosine_Sim']), 4),
            'Abstract_Snippet': row['Abstract'][:260] + '...',
        })
    ood_table = pd.DataFrame(ood_rows)
    ood_table.to_csv(os.path.join(tables_dir, 'problem_4d_ood_top2_articles.csv'), index=False)

    sim_stats_df = pd.DataFrame([
        {
            'Query_Type': 'In-Domain (GLP-1 Cardiovascular)',
            'Mean_Cosine_Sim': round(float(np.mean(in_cos_sims)), 4),
            'Std_Cosine_Sim': round(float(np.std(in_cos_sims)), 4),
            'Min_Cosine_Sim': round(float(np.min(in_cos_sims)), 4),
            'Max_Cosine_Sim': round(float(np.max(in_cos_sims)), 4),
            'Top1_PMID': str(top2_in_table.iloc[0]['PMID']),
            'Top2_PMID': str(top2_in_table.iloc[1]['PMID']),
        },
        {
            'Query_Type': 'Out-of-Domain (Tectonic Subduction)',
            'Mean_Cosine_Sim': round(float(np.mean(ood_cos_sims)), 4),
            'Std_Cosine_Sim': round(float(np.std(ood_cos_sims)), 4),
            'Min_Cosine_Sim': round(float(np.min(ood_cos_sims)), 4),
            'Max_Cosine_Sim': round(float(np.max(ood_cos_sims)), 4),
            'Top1_PMID': str(ood_table.iloc[0]['PMID']),
            'Top2_PMID': str(ood_table.iloc[1]['PMID']),
        },
    ])
    sim_stats_df.to_csv(os.path.join(tables_dir, 'problem_4_similarity_comparison.csv'), index=False)

    print("\nTop 2 Articles Retrieved for Out-of-Domain Query:")
    print(ood_table[['Rank', 'PMID', 'Year', 'Journal', 'Title', 'OOD_Cosine_Similarity']].to_string(index=False))
    print("\nSimilarity Distribution Comparison Across All 100 Abstracts:")
    print(sim_stats_df.to_string(index=False))

    # Plot Cosine Similarity Distributions & Top-2 Scores (In-Domain vs. Out-of-Domain)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    axes[0].hist(in_cos_sims, bins=18, alpha=0.72, color='#1E3A5F', edgecolor='white', label='In-Domain Query (GLP-1 CV)')
    axes[0].hist(ood_cos_sims, bins=18, alpha=0.72, color='#D97706', edgecolor='white', label='Out-of-Domain Query (Tectonics)')
    axes[0].axvline(np.max(in_cos_sims), color='#1E3A5F', linestyle='--', linewidth=1.3, label=f"In-Domain Max ({np.max(in_cos_sims):.4f})")
    axes[0].axvline(np.max(ood_cos_sims), color='#D97706', linestyle='--', linewidth=1.3, label=f"OOD Max ({np.max(ood_cos_sims):.4f})")
    axes[0].set_title('Cosine Similarity Distribution Across 100 PubMed Abstracts', fontsize=11, fontweight='bold')
    axes[0].set_xlabel('Cosine Similarity')
    axes[0].set_ylabel('Number of Abstracts')
    axes[0].legend(fontsize=8.5)
    axes[0].grid(True, linestyle=':', alpha=0.6)

    in_top5 = np.sort(in_cos_sims)[::-1][:5]
    ood_top5 = np.sort(ood_cos_sims)[::-1][:5]
    ranks = np.arange(1, 6)
    width = 0.36

    axes[1].bar(ranks - width / 2, in_top5, width=width, color='#1E3A5F', label='In-Domain Query Top-5')
    axes[1].bar(ranks + width / 2, ood_top5, width=width, color='#D97706', label='Out-of-Domain Query Top-5')
    for idx_r in range(5):
        axes[1].text(ranks[idx_r] - width / 2, in_top5[idx_r] + 0.015, f"{in_top5[idx_r]:.3f}", ha='center', fontsize=8)
        axes[1].text(ranks[idx_r] + width / 2, ood_top5[idx_r] + 0.015, f"{ood_top5[idx_r]:.3f}", ha='center', fontsize=8)

    axes[1].set_title('Top-5 Retrieved Document Cosine Similarities', fontsize=11, fontweight='bold')
    axes[1].set_xlabel('Retrieval Rank')
    axes[1].set_ylabel('Cosine Similarity')
    axes[1].set_xticks(ranks)
    axes[1].set_ylim([0.0, max(in_top5) + 0.12])
    axes[1].legend(fontsize=9)
    axes[1].grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    fig_path = os.path.join(figures_dir, 'problem_4_rag_similarity_analysis.png')
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.show()

    print(f"\nSaved tables to: {tables_dir}", flush=True)
    print(f"Saved figure to: {figures_dir}", flush=True)


main()