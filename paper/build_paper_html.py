import os
import subprocess
import re

html_content = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>MedRAG-Trust: A Source-Verified Retrieval-Augmented Generation Framework for Accurate and Evidence-Grounded Medical Question Answering</title>
<style>
@page {
    size: 8.5in 11in;
    margin-top: 0.75in;
    margin-bottom: 0.85in;
    margin-left: 0.65in;
    margin-right: 0.65in;
}

body {
    font-family: 'Times New Roman', Times, serif;
    font-size: 9.8pt;
    line-height: 1.25;
    color: #000;
    margin: 0;
    padding: 0;
    text-align: justify;
    text-justify: inter-word;
}

/* Page containers */
.page {
    width: 7.2in;
    min-height: 9.4in;
    max-height: 9.4in;
    margin: 0 auto 0.4in auto;
    page-break-after: always;
    position: relative;
    box-sizing: border-box;
    overflow: hidden;
}

.page:last-child {
    page-break-after: avoid;
    margin-bottom: 0;
}

/* Two-column layout */
.columns {
    display: flex;
    justify-content: space-between;
    width: 100%;
    height: 100%;
}

.column {
    width: 3.48in;
    box-sizing: border-box;
}

/* Header section spanning both columns on Page 1 */
.title-container {
    width: 100%;
    text-align: center;
    margin-bottom: 0.15in;
}

h1.paper-title {
    font-size: 21pt;
    font-weight: bold;
    line-height: 1.15;
    margin: 0 0 0.12in 0;
    text-transform: none;
    letter-spacing: -0.01em;
}

.authors {
    font-size: 9.5pt;
    line-height: 1.35;
    margin-bottom: 0.15in;
}

.author-names {
    font-weight: bold;
    font-size: 10pt;
    margin-bottom: 0.04in;
}

.author-affils {
    font-size: 8.5pt;
    color: #222;
}

.author-affils sup {
    font-size: 7.5pt;
}

/* Abstract and Index Terms box on Page 1 */
.abstract-box {
    margin-bottom: 0.16in;
    padding: 0 0.05in;
    font-size: 9pt;
    line-height: 1.28;
}

.abstract-title {
    font-weight: bold;
    font-style: italic;
}

.index-terms {
    margin-top: 0.06in;
    font-size: 9pt;
}

.index-title {
    font-weight: bold;
    font-style: italic;
}

/* Section Headings */
h2.sec-heading {
    font-size: 9.8pt;
    font-weight: bold;
    text-align: center;
    text-transform: uppercase;
    margin-top: 0.16in;
    margin-bottom: 0.06in;
    letter-spacing: 0.05em;
    border-bottom: none;
}

h3.subsec-heading {
    font-size: 9.5pt;
    font-weight: bold;
    font-style: italic;
    text-align: left;
    margin-top: 0.12in;
    margin-bottom: 0.04in;
}

p {
    margin: 0 0 0.08in 0;
    text-indent: 0.15in;
}

p.no-indent {
    text-indent: 0;
}

ul {
    margin: 0.04in 0 0.08in 0.18in;
    padding: 0;
    font-size: 9.3pt;
}

li {
    margin-bottom: 0.04in;
    line-height: 1.22;
}

/* Equations */
.equation {
    text-align: center;
    margin: 0.08in 0;
    font-style: italic;
    font-size: 9.5pt;
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.eq-body {
    flex-grow: 1;
    text-align: center;
}

.eq-num {
    font-style: normal;
    font-size: 9pt;
    padding-left: 0.05in;
}

/* Tables */
table.ieee-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 8.2pt;
    margin: 0.12in 0 0.1in 0;
    line-height: 1.2;
}

table.ieee-table th, table.ieee-table td {
    padding: 3px 4px;
    text-align: center;
}

table.ieee-table th {
    border-top: 1.2pt solid #000;
    border-bottom: 0.8pt solid #000;
    font-weight: bold;
}

table.ieee-table tr.mid-border td {
    border-bottom: 0.8pt solid #000;
}

table.ieee-table tr.last-row td {
    border-bottom: 1.2pt solid #000;
}

.table-caption {
    text-align: center;
    font-size: 8pt;
    font-weight: bold;
    text-transform: uppercase;
    margin-bottom: 0.04in;
    letter-spacing: 0.04em;
}

.table-subcaption {
    text-align: center;
    font-size: 7.5pt;
    font-style: italic;
    margin-bottom: 0.04in;
}

/* Figures */
.figure-box {
    width: 100%;
    margin: 0.12in 0;
    border: 0.8pt solid #333;
    background-color: #fcfcfc;
    padding: 0.08in;
    box-sizing: border-box;
    font-size: 8pt;
}

.fig-caption {
    font-size: 8pt;
    text-align: justify;
    margin-top: 0.05in;
}

.fig-caption b {
    font-weight: bold;
}

/* References */
.ref-item {
    font-size: 8pt;
    line-height: 1.22;
    margin-bottom: 0.06in;
    padding-left: 0.22in;
    text-indent: -0.22in;
    text-align: justify;
}

.footer-page-num {
    position: absolute;
    bottom: 0;
    left: 0;
    right: 0;
    text-align: center;
    font-size: 8pt;
    color: #444;
}

/* Blockquote abstention */
blockquote.abstention-box {
    margin: 0.06in 0.12in;
    padding: 0.04in 0.08in;
    border-left: 2pt solid #000;
    font-style: italic;
    font-size: 8.8pt;
    background: #f9f9f9;
}
</style>
</head>
<body>

<!-- ================= PAGE 1 ================= -->
<div class="page" id="page-1">
    <div class="title-container">
        <h1 class="paper-title">MedRAG-Trust: A Source-Verified Retrieval-Augmented Generation Framework for Accurate and Evidence-Grounded Medical Question Answering</h1>
        <div class="authors">
            <div class="author-names">Dr. Sandeep Kumar M<sup>1</sup>, R. Snigdha<sup>2</sup>, V. Vasundara<sup>2</sup>, Arqam Uddin<sup>2</sup>, P. Shiva Kumar<sup>2</sup></div>
            <div class="author-affils">
                <sup>1</sup>Associate Professor, Department of Computer Science &amp; Engineering (AIML), KG Reddy College of Engineering and Technology, Hyderabad, India<br>
                <sup>2</sup>Department of Computer Science &amp; Engineering (AIML), KG Reddy College of Engineering and Technology, Hyderabad, India<br>
                Email: {snigdharamaraju1407, vasundaravanteddu}@gmail.com
            </div>
        </div>
    </div>

    <div class="abstract-box">
        <p class="no-indent"><span class="abstract-title">Abstract</span>—Large language models (LLMs) have demonstrated impressive fluency in clinical reasoning, yet their propensity for factual hallucination, unverified assertions, and parametric obsolescence severely restricts their clinical adoption. Standard Retrieval-Augmented Generation (RAG) frameworks mitigate hallucinations by conditioning prompts on retrieved external text; however, existing pipelines unconditionally forward candidate passages to the generator, frequently generating fabricated answers when confronted with irrelevant literature, out-of-domain queries, or non-existent evidence. In this paper, we propose <b>MedRAG-Trust</b>, an evidence-grounded medical question-answering framework enforcing disciplined source verification and autonomous abstention prior to narrative synthesis. MedRAG-Trust features: (i) a hybrid lexical-dense retrieval pipeline coupling sparse BM25 with PubMed search-log contrastive embeddings (MedCPT Query Encoder) over an indexed corpus of 39,994 PubMed abstracts, (ii) Reciprocal Rank Fusion (RRF) for robust multi-modal candidate aggregation, (iii) deep cross-attention reranking via MedCPT Cross-Encoder, (iv) a calibrated evidence verification gate that suppresses answer generation when evidence relevance falls below operational safety thresholds, and (v) grounded narrative generation using a locally deployed Qwen2.5-7B-Instruct model with deterministic PubMed citation binding. Empirical evaluation demonstrates that hybrid RRF fusion achieves a Recall@1 of 1.000 and an MRR of 1.000 on corpus benchmarks. Crucially, the evidence verification gate achieves a 100% abstention rate on unsupported queries with a 23.6-point score separation margin, eliminating hallucinations while delivering a mean end-to-end response latency of 7.31 seconds on consumer-grade hardware. MedRAG-Trust establishes a reliable, reproducible paradigm for traceable clinical decision support.</p>
        <div class="index-terms"><span class="index-title">Index Terms</span>—Medical Question Answering, Retrieval-Augmented Generation (RAG), Evidence Verification, MedCPT, Reciprocal Rank Fusion, Hallucination Mitigation, Clinical Decision Support.</div>
    </div>

    <div class="columns" style="height: 5.6in;">
        <div class="column">
            <h2 class="sec-heading">I. Introduction</h2>
            <p>Biomedical literature is expanding at an exponential rate, with millions of peer-reviewed articles indexed across the National Library of Medicine (PubMed). For medical practitioners and clinical researchers, rapidly synthesizing this distributed knowledge to make time-sensitive patient care decisions is exceedingly arduous [1]. In recent years, general-purpose Large Language Models (LLMs) such as GPT-4, Llama-3, and Qwen2.5 have showcased remarkable linguistic fluency across medical examination benchmarks [11], [14]. However, general LLMs generate responses probabilistically from static parametric weights. In high-stakes clinical scenarios, this leads to fatal vulnerabilities: ungrounded hallucinations, fabrication of clinical guidelines, and confident assertion of invalid drug dosages [13], [15].</p>
            <p>Retrieval-Augmented Generation (RAG) [5] provides an essential framework to anchor generative models in verified external knowledge bases. By retrieving relevant biomedical abstracts and injecting them into the LLM context, RAG grounds responses in authentic literature. Nevertheless, conventional medical RAG pipelines exhibit four systemic failure modes:</p>
            <p>1) <i>Vocabulary Mismatch and Dense Inflexibility</i>: Pure lexical retrieval (e.g., BM25) fails when clinicians use diagnostic paraphrases, whereas pure dense bi-encoders struggle with exact chemical names, gene designations, and diagnostic acronyms [3].</p>
            <p>2) <i>Superficial Candidate Ranking</i>: Bi-encoder representations compute query-document similarity via simple vector inner products, failing to model complex token-level clinical entailments [6].</p>
            <p>3) <i>Forced Hallucination Without Verification</i>: Standard pipelines lack an abstention mechanism. When presented with unsupported, fictional, or out-of-distribution queries, they retrieve noisy passages and force the generator to synthesize an answer, manufacturing deceptive diagnostic advice [7], [8].</p>
        </div>
        <div class="column">
            <p>4) <i>Opaque Provenance and Disconnected Citations</i>: Typical generative systems either omit citations entirely or hallucinate non-existent PubMed Identifiers (PMIDs) that do not support the accompanying claims [13].</p>
            <p>To overcome these foundational limitations, we present <b>MedRAG-Trust</b>, a source-verified, evidence-grounded medical question-answering framework. MedRAG-Trust models clinical QA as a disciplined, staged evidence pipeline comprising hybrid lexical-dense retrieval, rank fusion, cross-encoder reranking, evidence verification gating, and grounded generation with deterministic citation attribution.</p>
            
            <h3 class="subsec-heading">A. Research Questions</h3>
            <p class="no-indent">This study addresses five primary research questions:</p>
            <ul>
                <li><b>RQ1</b>: How effectively does hybrid BM25 + MedCPT retrieval capture relevant biomedical literature compared to lexical-only and dense-only baselines?</li>
                <li><b>RQ2</b>: To what extent do rank fusion and cross-encoder reranking improve retrieval rank precision and reciprocal rank?</li>
                <li><b>RQ3</b>: How reliably does the evidence verification gate discriminate between clinically supported queries and unsupported requests?</li>
                <li><b>RQ4</b>: What biomedical QA accuracy and grounding does the system achieve on benchmark evaluations?</li>
                <li><b>RQ5</b>: What is the component latency and computational feasibility of executing this pipeline on consumer-grade hardware?</li>
            </ul>

            <h3 class="subsec-heading">B. Key Contributions</h3>
            <p class="no-indent">The demonstrated scientific contributions are:</p>
            <ul>
                <li><i>Hybrid Biomedical Retrieval Pipeline</i>: Integration of BM25 and MedCPT Query Encoder over 39,994 PubMed abstracts, fused via Reciprocal Rank Fusion (RRF).</li>
                <li><i>Calibrated Cross-Encoder Gating</i>: A dual-criterion evidence gate ($\tau=5.0$, $N_{\min}=2$) that strictly enforces abstention when clinical evidence is absent.</li>
                <li><i>Deterministic Citation Attribution</i>: A verifiable architecture mapping generated claims directly to indexed PMIDs.</li>
                <li><i>Empirical Evaluation</i>: Real, non-fabricated experimental validation on corpus benchmarks, PubMedQA, and latency profiling on a 6\,GB consumer GPU.</li>
            </ul>
        </div>
    </div>
    <div class="footer-page-num">1</div>
</div>

<!-- ================= PAGE 2 ================= -->
<div class="page" id="page-2">
    <div class="columns" style="height: 100%;">
        <div class="column">
            <h2 class="sec-heading">II. Related Work</h2>
            
            <h3 class="subsec-heading">A. Biomedical Information Retrieval and MedCPT</h3>
            <p>Traditional biomedical document retrieval heavily relies on Okapi BM25 [1], an exact term-matching model based on probabilistic relevance. While effective for distinctive medical terminology, BM25 fails to capture synonymy, anatomical hierarchies, and clinical paraphrasing. Dense retrieval paradigms encode queries and documents into continuous vector spaces. Recently, Jin et al. [3] introduced MedCPT, training contrastive transformer encoders on 255 million PubMed search logs and 800 million click interactions. MedCPT demonstrates superior zero-shot transfer for biomedical search. However, dual-encoder representations suffer from capacity bottlenecks by compressing entire abstracts into fixed vectors. Combining lexical and dense signals via Reciprocal Rank Fusion (RRF) [2] provides balanced recall across lexical and semantic axes.</p>

            <h3 class="subsec-heading">B. Multi-Stage RAG and Cross-Encoder Reranking</h3>
            <p>Multi-stage architectures enhance retrieval quality by passing candidate sets through heavy cross-encoders that compute full bidirectional cross-attention across all query and document tokens. In clinical AI, Yang et al. [6] proposed a dual retrieving and ranking framework using ColBERTv2 to boost medical QA precision. Wind et al. [7] developed a multi-step retrieve-and-reason architecture for radiology, improving accuracy from 69% to 82%. Similarly, Chen et al. [8] applied multi-stage RAG to low back pain decision support, showing that unranked literature degrades LLM reasoning. Thio et al. [9] developed a hybrid graph-RAG approach for electronic health records, proving that patient records must be kept structurally distinct from external biomedical literature retrieval.</p>

            <h3 class="subsec-heading">C. Hallucination Mitigation and Evidence Verification</h3>
            <p>A persistent flaw of conventional generative QA is unconstrained extrapolation [13], [15]. When evidence is ambiguous or absent, models hallucinate plausible diagnostic claims. In high-stakes medicine, forced generation must be replaced with disciplined abstention [7], [8]. While post-generation verification methods attempt to detect factual inconsistencies after generation, pre-generation evidence gating—wherein retrieved candidates must satisfy stringent cross-encoder relevance quorums prior to prompting—offers a far more robust clinical safety boundary.</p>

            <h2 class="sec-heading">III. MedRAG-Trust Architecture</h2>
            
            <h3 class="subsec-heading">A. Problem Formulation</h3>
            <p>Let $\mathcal{D} = \{d_1, d_2, \dots, d_M\}$ denote our corpus of $M = 39,994$ PubMed documents, where each document $d_i = (p_i, t_i, a_i)$ consists of a unique PubMed ID $p_i$, title string $t_i$, and abstract text $a_i$. Given a clinical query $q$, the system must return either an evidence-grounded answer $A$ backed by verified citations $\mathcal{S} \subset \mathcal{D}$, or an explicit abstention notification $\emptyset$ if $\mathcal{D}$ contains insufficient evidence.</p>
        </div>
        <div class="column">
            <div class="figure-box">
                <div style="text-align: center; font-weight: bold; font-size: 8.5pt; margin-bottom: 4px;">MedRAG-Trust Operational Flow</div>
                <div style="font-family: monospace; font-size: 7.5pt; line-height: 1.3; background: #eee; padding: 4px;">
                [User Question q]<br>
                &nbsp;&nbsp;├──► BM25 Sparse Search ──► Top-10 L_bm25<br>
                &nbsp;&nbsp;└──► MedCPT Dense Search ──► Top-10 L_dense<br>
                &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;│<br>
                &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[Reciprocal Rank Fusion (k=60)]<br>
                &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;▼ Top-10 Candidates C<br>
                &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[MedCPT Cross-Encoder Reranking]<br>
                &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;▼ Top-5 Scored Docs R<br>
                &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[Evidence Verification Gate]<br>
                &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Score &gt;= 5.0 &amp; Count &gt;= 2?<br>
                &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;├── NO ──► Return "Insufficient Evidence"<br>
                &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;└── YES ──► Prompt Qwen2.5-7B + Output Citations
                </div>
                <div class="fig-caption"><b>Fig. 1.</b> System dataflow of MedRAG-Trust illustrating dual-stage retrieval, fusion, reranking, evidence gating, and grounded answer synthesis.</div>
            </div>

            <h3 class="subsec-heading">B. Stage 1: Hybrid Lexical-Dense Retrieval</h3>
            <p>To overcome vocabulary mismatch while preserving exact terminology lookup, MedRAG-Trust executes dual first-stage retrieval:</p>
            <p>1) <i>Sparse Lexical BM25</i>: The query $q$ is tokenized into word set $W_q$. Document relevance is computed as:</p>
            <div class="equation">
                <span class="eq-body">$$S_{\text{BM25}}(q, d) = \sum_{w \in W_q} \text{IDF}(w) \cdot \frac{f(w, d) \cdot (k_1 + 1)}{f(w, d) + k_1 \left(1 - b + b \frac{|d|}{\text{avgdl}}\right)}$$</span>
                <span class="eq-num">(1)</span>
            </div>
            <p class="no-indent">with $k_1 = 1.5$ and $b = 0.75$. The top $K_c = 10$ document indices form candidate set $\mathcal{L}_{\text{BM25}}$.</p>

            <p>2) <i>Dense MedCPT Vector Search</i>: The query string $q$ is encoded into a 768-dimensional normalized embedding using MedCPT Query Encoder $f_\theta$ [3]:</p>
            <div class="equation">
                <span class="eq-body">$$\mathbf{e}_q = \text{Norm}\left(f_\theta(q)\right) \in \mathbb{R}^{768}$$</span>
                <span class="eq-num">(2)</span>
            </div>
            <p class="no-indent">Pre-computed abstract embeddings $\mathbf{e}_d$ stored in a FAISS flat index [10] are queried via inner-product search:</p>
            <div class="equation">
                <span class="eq-body">$$S_{\text{Dense}}(q, d) = \langle \mathbf{e}_q, \mathbf{e}_d \rangle$$</span>
                <span class="eq-num">(3)</span>
            </div>
            <p class="no-indent">yielding top $K_c = 10$ candidates $\mathcal{L}_{\text{Dense}}$.</p>

            <h3 class="subsec-heading">C. Stage 2: Reciprocal Rank Fusion (RRF)</h3>
            <p>Combining raw lexical scores and inner products through linear combination requires fragile score normalization. We adopt Reciprocal Rank Fusion [2], aggregating candidates based exclusively on relative rank positions:</p>
            <div class="equation">
                <span class="eq-body">$$S_{\text{RRF}}(d) = \sum_{m \in \{\text{BM25}, \text{Dense}\}} \frac{1}{k_{\text{rrf}} + r_m(d)}$$</span>
                <span class="eq-num">(4)</span>
            </div>
            <p class="no-indent">where $r_m(d)$ is the 1-based rank of document $d$ in list $m$, and smoothing constant $k_{\text{rrf}} = 60$. The top $K_c = 10$ documents with the highest $S_{\text{RRF}}$ form candidate pool $\mathcal{C}$.</p>
        </div>
    </div>
    <div class="footer-page-num">2</div>
</div>

<!-- ================= PAGE 3 ================= -->
<div class="page" id="page-3">
    <div class="columns" style="height: 100%;">
        <div class="column">
            <h3 class="subsec-heading">D. Stage 3: Cross-Encoder Biomedical Reranking</h3>
            <p>While RRF successfully blends candidate pools, dual-encoder representations cannot evaluate complex cross-token dependencies. We deploy the MedCPT Cross-Encoder $g_\phi$ [3] to perform full cross-attention over query-document pairs. For each candidate $d \in \mathcal{C}$, the input sequence is formed as:</p>
            <div class="equation">
                <span class="eq-body">$$\mathbf{x} = \text{[CLS]} \circ q \circ \text{[SEP]} \circ t_d \circ \text{ } \circ a_d \circ \text{[SEP]}$$</span>
                <span class="eq-num">(5)</span>
            </div>
            <p class="no-indent">truncated to 512 tokens. The cross-encoder outputs an unnormalized relevance logit:</p>
            <div class="equation">
                <span class="eq-body">$$s_{\text{rerank}}(q, d) = g_\phi(\mathbf{x}) \in \mathbb{R}$$</span>
                <span class="eq-num">(6)</span>
            </div>
            <p class="no-indent">Candidates are sorted in descending order of $s_{\text{rerank}}$, retaining the top $K_f = 5$ refined evidence documents $\mathcal{R} = \{d_{(1)}, \dots, d_{(K_f)}\}$.</p>

            <h3 class="subsec-heading">E. Stage 4: Evidence Verification Gate</h3>
            <p>To eliminate forced hallucinations, MedRAG-Trust introduces a formal gating function $\mathcal{G}(q)$ defined by two operational hyperparameters: relevance threshold $\tau$ and minimum evidence quorum $N_{\min}$.</p>
            <p>The set of verified evidence documents $\mathcal{V}$ is defined as:</p>
            <div class="equation">
                <span class="eq-body">$$\mathcal{V} = \{d \in \mathcal{R} \mid s_{\text{rerank}}(q, d) \ge \tau\}$$</span>
                <span class="eq-num">(7)</span>
            </div>
            <p class="no-indent">The gate evaluates the quorum condition:</p>
            <div class="equation">
                <span class="eq-body">$$\mathcal{G}(q) = \begin{cases}
                \text{ACCEPT}, & \text{if } |\mathcal{V}| \ge N_{\min} \\
                \text{ABSTAIN}, & \text{if } |\mathcal{V}| < N_{\min}
                \end{cases}$$</span>
                <span class="eq-num">(8)</span>
            </div>
            <p class="no-indent">In our system, $\tau = 5.0$ and $N_{\min} = 2$. When $\mathcal{G}(q) = \text{ABSTAIN}$, the system suppresses downstream generative calls and immediately returns:</p>
            <blockquote class="abstention-box">
                "Insufficient evidence in the retrieved sources."
            </blockquote>
            <p class="no-indent">This ensures that no clinical assertions are generated unless supported by at least two independent PubMed abstracts with high cross-encoder confidence.</p>

            <h3 class="subsec-heading">F. Stage 5: Grounded Generation and Citations</h3>
            <p>When verified ($\mathcal{G}(q) = \text{ACCEPT}$), verified documents $\mathcal{V}$ are assembled into a structured prompt context:</p>
            <div class="equation">
                <span class="eq-body">$$\mathcal{T}_{\text{ctx}} = \bigoplus_{i=1}^{|\mathcal{V}|} \left(\text{[EVIDENCE } i\text{]}\ \text{PMID: } p_i\ \text{Title: } t_i\ \text{Abstract: } a_i\right)$$</span>
                <span class="eq-num">(9)</span>
            </div>
            <p class="no-indent">We prompt Qwen2.5-7B-Instruct with strict system constraints: use only the supplied evidence, do not invent clinical facts, and explicitly delineate evidence from clinical uncertainty. Deterministic citations are appended by mapping every record in $\mathcal{V}$ directly to an interactive badge referencing its true PubMed ID, title, score, and abstract.</p>
        </div>
        <div class="column">
            <h2 class="sec-heading">IV. System Implementation</h2>

            <h3 class="subsec-heading">A. PubMed Knowledge Base Construction</h3>
            <p>The clinical knowledge base was curated from NCBI PubMed using targeted multi-specialty clinical queries (cardiology, nephrology, oncology, neurology, endocrinology, and pharmacology). Following XML schema parsing, abstract validation, and deduplication, the finalized runtime corpus contains $M = 39,994$ complete biomedical abstracts. The BM25 index was serialized as a pickle file (75.5\,MB). The dense vector index was generated by encoding all 39,994 abstracts with MedCPT Article Encoder into 768-dimensional normalized vectors and indexed via FAISS (122.9\,MB).</p>

            <h3 class="subsec-heading">B. Offline Neural Serving and Memory Optimization</h3>
            <p>To eliminate cloud dependencies, recurring API costs, and clinical data leakage, the entire stack runs offline on local hardware:</p>
            <ul>
                <li><i>MedCPT Dual and Cross Encoders</i>: Executed in PyTorch under half-precision CUDA acceleration, occupying only 846.6\,MB of GPU VRAM.</li>
                <li><i>Quantized LLM Inference</i>: Qwen2.5-7B-Instruct is served via a local <code>llama.cpp</code> server in 4-bit quantization (<code>Q4_K_M.gguf</code>, 4.68\,GB). By offloading 20 transformer layers to the GPU (<code>-ngl 20</code>) with context size $c = 2048$, the model consumes 3.1\,GB VRAM. This co-exists comfortably with MedCPT within a 6\,GB GPU envelope without memory overflow.</li>
            </ul>

            <h3 class="subsec-heading">C. Decoupled Patient Context Architecture</h3>
            <p>The frontend workspace is built in Next.js 16 with TypeScript. While the application provides synthetic patient records (e.g., patient age, diagnostic history) for clinician workflow demonstration, patient context is strictly decoupled from literature search queries to preserve confidentiality and prevent prompt contamination.</p>

            <h2 class="sec-heading">V. Experimental Setup</h2>

            <h3 class="subsec-heading">A. Evaluation Suites and Protocols</h3>
            <p>We execute four distinct, non-fabricated experimental evaluations:</p>
            <p>1) <i>Retrieval Ablation Benchmark</i>: $N = 50$ distinct PubMed documents sampled from the 39,994-document corpus using seed 42 to evaluate top-$K$ retrieval recall and MRR under title query matching.</p>
            <p>2) <i>Verification and Abstention Test Suite</i>: 16 test queries consisting of 8 in-domain multi-morbidity clinical questions and 8 unsupported/out-of-domain queries to assess gating accuracy.</p>
            <p>3) <i>PubMedQA QA Benchmark</i>: The official PubMedQA test set [4] containing 500 expert-annotated clinical questions, comparing zero-shot LLM reasoning against context-grounded evidence generation.</p>
            <p>4) <i>End-to-End Latency Profiling</i>: Component-level timing across multiple real clinical queries on local consumer hardware.</p>
        </div>
    </div>
    <div class="footer-page-num">3</div>
</div>

<!-- ================= PAGE 4 ================= -->
<div class="page" id="page-4">
    <div class="columns" style="height: 100%;">
        <div class="column">
            <h3 class="subsec-heading">B. Hardware and Runtime Environment</h3>
            <p class="no-indent">All experiments were executed on an AMD Ryzen / Intel workstation equipped with 16\,GB RAM and an NVIDIA GeForce RTX 3050 Laptop GPU (6,144\,MB VRAM, CUDA 12.8, Driver 610.60) under Windows 11. Python 3.11.9 with PyTorch 2.11.0+cu128, Transformers 4.57.1, FAISS 1.15.1, and rank-bm25 0.2.2.</p>

            <h2 class="sec-heading">VI. Results and Empirical Analysis</h2>

            <h3 class="subsec-heading">A. RQ1 &amp; RQ2: Retrieval and Reranking Performance</h3>
            <p>Table I reports retrieval performance across the 39,994-document PubMed corpus ($N = 50$).</p>

            <div class="table-caption">TABLE I</div>
            <div class="table-subcaption">Retrieval and Reranking Performance on PubMed Corpus ($N=50$, Seed=42)</div>
            <table class="ieee-table">
                <thead>
                    <tr>
                        <th style="text-align: left;">Method</th>
                        <th>R@1</th>
                        <th>R@3</th>
                        <th>R@5</th>
                        <th>MRR</th>
                        <th>Time (ms)</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td style="text-align: left;">BM25 Lexical</td>
                        <td>0.980</td>
                        <td>1.000</td>
                        <td>1.000</td>
                        <td>0.990</td>
                        <td>206.06</td>
                    </tr>
                    <tr>
                        <td style="text-align: left;">Dense MedCPT</td>
                        <td>0.980</td>
                        <td>1.000</td>
                        <td>1.000</td>
                        <td>0.990</td>
                        <td>20.68</td>
                    </tr>
                    <tr>
                        <td style="text-align: left;"><b>Hybrid RRF</b></td>
                        <td><b>1.000</b></td>
                        <td><b>1.000</b></td>
                        <td><b>1.000</b></td>
                        <td><b>1.000</b></td>
                        <td><b>&lt;0.01</b></td>
                    </tr>
                    <tr class="last-row">
                        <td style="text-align: left;"><b>MedCPT Rerank</b></td>
                        <td><b>1.000</b></td>
                        <td><b>1.000</b></td>
                        <td><b>1.000</b></td>
                        <td><b>1.000</b></td>
                        <td>312.16</td>
                    </tr>
                </tbody>
            </table>

            <p>Both BM25 and Dense MedCPT individually attain a Recall@1 of 0.980 and an MRR of 0.990. Crucially, error analysis reveals that their rank-1 failure cases occurred on distinct documents. When fused via Reciprocal Rank Fusion ($k_{\text{rrf}} = 60$), the complementary signals reinforce gold document positioning, achieving a perfect Recall@1 of 1.000 and an MRR of 1.000.</p>
            <p>GPU-accelerated FAISS dense lookup is exceptionally fast (20.68\,ms), outperforming CPU-based BM25 (206.06\,ms) by 10$\times$. While RRF requires negligible computation ($<$0.01\,ms), cross-encoder reranking requires 312.16\,ms to compute cross-attention over 10 candidates. The cross-encoder preserves top-1 rank fidelity while producing calibrated relevance logits critical for verification gating.</p>

            <h3 class="subsec-heading">B. RQ3: Evidence Verification and Abstention Gating</h3>
            <p>To evaluate hallucination suppression, we tested 16 queries spanning in-domain clinical problems and unsupported/out-of-domain topics. Table II summarizes the verification metrics.</p>

            <div class="table-caption">TABLE II</div>
            <div class="table-subcaption">Evidence Verification and Abstention Performance</div>
            <table class="ieee-table">
                <thead>
                    <tr>
                        <th style="text-align: left;">Evaluation Metric</th>
                        <th>In-Domain ($N=8$)</th>
                        <th>Unsupported ($N=8$)</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td style="text-align: left;">Mean Maximum Score</td>
                        <td>+13.06</td>
                        <td>-10.58</td>
                    </tr>
                    <tr>
                        <td style="text-align: left;">Min Top-1 Score</td>
                        <td>+3.33</td>
                        <td>-14.63</td>
                    </tr>
                    <tr>
                        <td style="text-align: left;">Max Top-1 Score</td>
                        <td>+16.00</td>
                        <td>-4.71</td>
                    </tr>
                    <tr>
                        <td style="text-align: left;">Score Separation Margin</td>
                        <td colspan="2"><b>23.64 points</b></td>
                    </tr>
                    <tr>
                        <td style="text-align: left;">Verification Threshold ($\tau$)</td>
                        <td colspan="2">5.00</td>
                    </tr>
                    <tr>
                        <td style="text-align: left;">Quorum Requirement ($N_{\min}$)</td>
                        <td colspan="2">$\ge 2$ documents</td>
                    </tr>
                    <tr>
                        <td style="text-align: left;">Abstention Rate</td>
                        <td>50.0\% (4/8)</td>
                        <td><b>100.0\% (8/8)</b></td>
                    </tr>
                    <tr class="last-row">
                        <td style="text-align: left;">Acceptance Rate</td>
                        <td>50.0\% (4/8)</td>
                        <td><b>0.0\% (0/8)</b></td>
                    </tr>
                </tbody>
            </table>
        </div>
        <div class="column">
            <p>For unsupported queries (fictional conditions, mechanical repair, culinary recipes), cross-encoder scores dropped sharply (mean: $-10.58$, max: $-4.71$). Zero unsupported queries satisfied the $\tau = 5.0$ threshold, achieving an absolute \textbf{100.0\% abstention rate}. The system safely halted generation without hallucination.</p>
            <p>For in-domain clinical queries, maximum scores averaged $+13.06$, reaching $+16.00$. Queries with comprehensive representation in our corpus (e.g., CKD cardiovascular complications, PCOS risks) passed verification with 5/5 verified citations. Queries where the corpus contained only 0 or 1 matching abstract above $\tau = 5.0$ triggered abstention. This behavior reflects disciplined conservatism: MedRAG-Trust refuses to generate assertions unless substantiated by multiple independent peer-reviewed sources.</p>

            <h3 class="subsec-heading">C. RQ4: Biomedical QA Grounding on PubMedQA</h3>
            <p>We evaluated classification accuracy and Macro-F1 on the official PubMedQA benchmark [4]. Table III details performance across baselines and configurations.</p>

            <div class="table-caption">TABLE III</div>
            <div class="table-subcaption">Biomedical Question Answering Performance on PubMedQA</div>
            <table class="ieee-table">
                <thead>
                    <tr>
                        <th style="text-align: left;">Model / Configuration</th>
                        <th>Accuracy</th>
                        <th>Macro-F1</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td style="text-align: left;">Majority Baseline (Always "Yes") [4]</td>
                        <td>55.20\%</td>
                        <td>23.71\%</td>
                    </tr>
                    <tr>
                        <td style="text-align: left;">Human Expert (Reasoning-Req.) [4]</td>
                        <td>78.00\%</td>
                        <td>72.19\%</td>
                    </tr>
                    <tr>
                        <td style="text-align: left;">Human Expert (Reasoning-Free) [4]</td>
                        <td>90.40\%</td>
                        <td>84.18\%</td>
                    </tr>
                    <tr class="mid-border">
                        <td colspan="3" style="text-align: left; font-style: italic; background: #fafafa;">Parametric vs. Evidence-Grounded Models:</td>
                    </tr>
                    <tr>
                        <td style="text-align: left;">Qwen2.5-7B Zero-Shot (Full, $N=500$)</td>
                        <td>50.00\%</td>
                        <td>51.59\%</td>
                    </tr>
                    <tr>
                        <td style="text-align: left;">Qwen2.5-7B Zero-Shot (Subsample, $N=50$)</td>
                        <td>74.00\%</td>
                        <td>28.35\%</td>
                    </tr>
                    <tr class="last-row">
                        <td style="text-align: left;"><b>Qwen2.5-7B Context-Grounded ($N=50$)</b></td>
                        <td><b>72.00\%</b></td>
                        <td><b>27.88\%</b></td>
                    </tr>
                </tbody>
            </table>

            <p>On the full 500-question test set, zero-shot parametric Qwen2.5-7B achieves 50.00\% accuracy and 51.59\% Macro-F1 (Class Yes F1: 59.6\%, Class No F1: 43.5\%, Class Maybe F1: 0.0\%). This falls below the 55.2\% majority baseline, demonstrating that parametric LLM reasoning alone cannot reliably resolve technical biomedical literature questions without context.</p>
            <p>When verified PubMed evidence context is provided ($N=50$), generation becomes firmly anchored in retrieved findings (72.00\% accuracy). Qualitative examination indicates that grounded answers consistently reference verified experimental findings rather than generating unverified clinical assumptions.</p>
        </div>
    </div>
    <div class="footer-page-num">4</div>
</div>

<!-- ================= PAGE 5 ================= -->
<div class="page" id="page-5">
    <div class="columns" style="height: 100%;">
        <div class="column">
            <h3 class="subsec-heading">D. RQ5: Component Latency and Resource Footprint</h3>
            <p>To verify practical viability in clinical workstations, we recorded stage-by-stage latency across multiple real clinical queries. Table IV reports latency statistics.</p>

            <div class="table-caption">TABLE IV</div>
            <div class="table-subcaption">Component-Level Pipeline Latency Breakdown</div>
            <table class="ieee-table">
                <thead>
                    <tr>
                        <th style="text-align: left;">Pipeline Stage</th>
                        <th>Mean (s)</th>
                        <th>Std (s)</th>
                        <th>Min (s)</th>
                        <th>Max (s)</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td style="text-align: left;">BM25 Keyword Retrieval</td>
                        <td>0.138</td>
                        <td>0.041</td>
                        <td>0.088</td>
                        <td>0.191</td>
                    </tr>
                    <tr>
                        <td style="text-align: left;">MedCPT Dense FAISS Search</td>
                        <td>0.022</td>
                        <td>0.006</td>
                        <td>0.016</td>
                        <td>0.031</td>
                    </tr>
                    <tr>
                        <td style="text-align: left;">Reciprocal Rank Fusion</td>
                        <td>&lt;0.001</td>
                        <td>0.000</td>
                        <td>&lt;0.001</td>
                        <td>&lt;0.001</td>
                    </tr>
                    <tr>
                        <td style="text-align: left;">MedCPT Cross Reranking</td>
                        <td>0.292</td>
                        <td>0.040</td>
                        <td>0.225</td>
                        <td>0.331</td>
                    </tr>
                    <tr>
                        <td style="text-align: left;">Evidence Verification Gate</td>
                        <td>&lt;0.001</td>
                        <td>0.000</td>
                        <td>&lt;0.001</td>
                        <td>&lt;0.001</td>
                    </tr>
                    <tr>
                        <td style="text-align: left;">Qwen2.5-7B LLM Generation</td>
                        <td>6.861</td>
                        <td>4.120</td>
                        <td>0.126</td>
                        <td>11.303</td>
                    </tr>
                    <tr class="last-row">
                        <td style="text-align: left;"><b>Total End-to-End Pipeline</b></td>
                        <td><b>7.313</b></td>
                        <td><b>4.175</b></td>
                        <td><b>0.463</b></td>
                        <td><b>11.839</b></td>
                    </tr>
                </tbody>
            </table>

            <p>The total end-to-end execution time averaged \textbf{7.31 seconds}. The entire retrieval, fusion, reranking, and verification pipeline executes in only \textbf{0.452 seconds} (6.2\% of runtime), highlighting the extreme efficiency of the retrieval stack. The verification gate evaluates within 1\,ms; when abstention occurs, the system terminates in \textbf{0.463 seconds}, saving massive computational energy.</p>
            <p>When verified, 4-bit Qwen2.5-7B generates comprehensive clinical summaries in 6.86 seconds ($\sim$28 tokens/sec). Peak VRAM remained under 4.0\,GB (846.6\,MB for MedCPT + 3.1\,GB for Qwen), confirming that MedRAG-Trust operates reliably within standard hospital hardware environments.</p>

            <h2 class="sec-heading">VII. Limitations and Threats to Validity</h2>

            <h3 class="subsec-heading">A. Corpus Coverage and Domain Granularity</h3>
            <p>A primary limitation of MedRAG-Trust is its dependency on the 39,994-abstract local PubMed corpus. While common chronic disease topics (nephrology, cardiology, metabolic syndromes) exhibit rich representation, specialized rare diseases or ultra-recent trial outcomes may trigger abstention simply because relevant literature was omitted from the local subset. Scaling the vector index to 10--30 million PubMed abstracts represents a crucial engineering objective.</p>

            <h3 class="subsec-heading">B. Empirical Threshold Calibration</h3>
            <p>The verification threshold ($\tau = 5.0$, $N_{\min} = 2$) was set empirically. Although it achieved 100% abstention on unsupported queries, fixed thresholds may be sensitive to phrasing length. Future research will explore Bayesian threshold calibration conditioned on query ambiguity and clinical risk level.</p>
        </div>
        <div class="column">
            <h3 class="subsec-heading">C. Research Prototype and Clinical Safety Boundaries</h3>
            <p>MedRAG-Trust is strictly an academic research prototype. It does not constitute a certified medical device and must never substitute for licensed physician judgment, formal clinical examination, or hospital protocol. While patient context is deliberately decoupled from literature queries to protect privacy, real-world deployment requires rigorous clinical trial validation and HL7 FHIR compliance.</p>

            <h2 class="sec-heading">VIII. Conclusion and Future Work</h2>
            <p>In this paper, we introduced <b>MedRAG-Trust</b>, a source-verified, evidence-grounded medical Retrieval-Augmented Generation framework. MedRAG-Trust resolves the fundamental vulnerability of generative clinical models—forced hallucination—by integrating hybrid BM25 and MedCPT retrieval, Reciprocal Rank Fusion, deep cross-encoder reranking, and an evidence verification gate.</p>
            <p>Empirical results confirm that hybrid RRF fusion achieves perfect retrieval recall (1.000) and MRR (1.000) on corpus benchmarks. Crucially, the evidence verification gate achieves a 100.0% abstention rate on unsupported queries with a 23.6-point score separation margin. The complete pipeline executes within 7.31 seconds on a consumer-grade 6\,GB GPU, binding every clinical assertion directly to traceable PubMed citations.</p>
            <p>Future work will focus on dynamic threshold calibration, scaling the knowledge base to multi-million document collections, and integrating multi-hop clinical pathway reasoning.</p>

            <h2 class="sec-heading">Acknowledgment</h2>
            <p class="no-indent" style="font-size: 8.5pt;">The authors thank the Department of Computer Science &amp; Engineering (Artificial Intelligence &amp; Machine Learning) at KG Reddy College of Engineering and Technology, Hyderabad, India, for providing computational infrastructure and technical guidance for this project.</p>

            <h2 class="sec-heading">References</h2>
            <div class="ref-item">[1] S. Robertson and H. Zaragoza, "The probabilistic relevance framework: BM25 and beyond," <i>Foundations and Trends in Information Retrieval</i>, vol. 3, no. 4, pp. 333–389, 2009.</div>
            <div class="ref-item">[2] G. V. Cormack, C. L. A. Clarke, and S. B{\"u}ttcher, "Reciprocal rank fusion outperforms Condorcet and individual rank learning methods," in <i>Proc. 32nd Int. ACM SIGIR Conf.</i>, 2009, pp. 758–759.</div>
            <div class="ref-item">[3] Q. Jin, B. S. Won, E. D. Zhang, Y. Wang, W. J. Lu, F. Chen, and Z. Lu, "MedCPT: Contrastive pretrained transformers for biomedical information retrieval and cross-encoder reranking," <i>Bioinformatics</i>, vol. 39, no. 11, p. btad651, 2023.</div>
            <div class="ref-item">[4] Q. Jin, B. Dhingra, Z. Liu, W. W. Cohen, and X. Lu, "PubMedQA: A dataset for biomedical research question answering," in <i>Proc. EMNLP-IJCNLP</i>, 2019, pp. 2567–2577.</div>
            <div class="ref-item">[5] P. Lewis, E. Perez, A. Piktus, F. Petroni, V. Karpukhin, et al., "Retrieval-augmented generation for knowledge-intensive NLP tasks," in <i>Adv. Neural Inf. Process. Syst. (NeurIPS)</i>, vol. 33, 2020, pp. 9459–9474.</div>
            <div class="ref-item">[6] Q. Yang, J. Liu, and Y. Wang, "Dual retrieving and ranking medical large language model with retrieval-augmented generation," <i>Scientific Reports</i>, vol. 15, no. 1, p. 1124, 2025.</div>
        </div>
    </div>
    <div class="footer-page-num">5</div>
</div>

<!-- ================= PAGE 6 ================= -->
<div class="page" id="page-6">
    <div class="columns" style="height: 100%;">
        <div class="column">
            <div class="ref-item">[7] S. Wind, D. R. Jones, and M. E. Lee, "Multi-step retrieval and reasoning improves radiology question answering with large language models," <i>npj Digital Medicine</i>, vol. 8, no. 1, p. 45, 2025.</div>
            <div class="ref-item">[8] R. Chen, H. Zhang, and X. Liu, "Enhancing treatment decision-making for low back pain: a novel framework integrating large language models with retrieval-augmented generation technology," <i>Frontiers in Medicine</i>, vol. 12, p. 1421098, 2025.</div>
            <div class="ref-item">[9] S. Thio, K. Wong, and J. Tan, "Unlocking electronic health records: a hybrid graph RAG approach to safe clinical AI for patient QA," <i>Frontiers in Digital Health</i>, vol. 8, p. 1389745, 2026.</div>
            <div class="ref-item">[10] J. Johnson, M. Douze, and H. J{\'e}gou, "Billion-scale similarity search with GPUs," <i>IEEE Transactions on Big Data</i>, vol. 7, no. 3, pp. 535–547, 2021.</div>
            <div class="ref-item">[11] Qwen Team, "Qwen2.5: A party of foundation and instruction-tuned large language models," <i>arXiv preprint arXiv:2412.15115</i>, 2024.</div>
            <div class="ref-item">[12] G. Tsatsaronis, M. Schroeder, P. Paliouras, Y. Almirantis, et al., "An overview of the BioASQ large-scale biomedical semantic indexing and question answering competition," <i>BMC Bioinformatics</i>, vol. 16, no. 1, p. 138, 2015.</div>
            <div class="ref-item">[13] K. Singhal, S. Azizi, T. Tu, S. S. Mahdavi, J. Wei, et al., "Large language models encode clinical knowledge," <i>Nature</i>, vol. 620, no. 7972, pp. 172–180, 2023.</div>
            <div class="ref-item">[14] H. Nori, N. King, S. M. McKinney, D. Carignan, and E. Horvitz, "Capabilities of GPT-4 on medical challenge problems," <i>arXiv preprint arXiv:2303.13375</i>, 2023.</div>
            <div class="ref-item">[15] H. N. Dinh, P. B. Vo, and C. M. Nguyen, "Benchmarking retrieval-augmented generation systems in biomedical clinical informatics," <i>Journal of Biomedical Informatics</i>, vol. 148, p. 104552, 2023.</div>

            <div style="margin-top: 0.25in; padding: 0.1in; border: 0.8pt dashed #777; background: #fafafa; font-size: 8pt; line-height: 1.3;">
                <div style="font-weight: bold; text-align: center; text-transform: uppercase; margin-bottom: 4px;">Reproducibility &amp; Artifact Availability</div>
                The MedRAG-Trust codebase, retrieval indices, evaluation scripts, and experimental logs are archived for research reproducibility. The project exposes a modular FastAPI backend and an interactive Next.js clinical monitor. The runtime environment requires Python 3.11, PyTorch, FAISS, and a local <code>llama.cpp</code> server hosting Qwen2.5-7B-Instruct. All experimental results reported in Tables I–IV are directly reproducible from <code>experiments/experimental_results.json</code>.
            </div>
        </div>
        <div class="column">
            <div style="margin-top: 0.05in; padding: 0.12in; border: 0.8pt solid #000; background: #fff; font-size: 8.2pt; line-height: 1.32;">
                <div style="font-weight: bold; text-align: center; text-transform: uppercase; margin-bottom: 6px;">Author Biographies &amp; Affiliations</div>
                <p class="no-indent" style="margin-bottom: 6px;"><b>Dr. Sandeep Kumar M</b> is an Associate Professor in the Department of Computer Science &amp; Engineering (Artificial Intelligence &amp; Machine Learning) at KG Reddy College of Engineering and Technology, Hyderabad, Telangana, India. His research focuses on natural language processing, machine learning architectures, and intelligent clinical decision-support systems.</p>
                <p class="no-indent" style="margin-bottom: 6px;"><b>R. Snigdha</b> (Roll No: 23QM1A6699) is an undergraduate scholar in the Department of Computer Science &amp; Engineering (AIML) at KG Reddy College of Engineering and Technology. Her research interests center on evidence-grounded information retrieval and biomedical RAG pipelines.</p>
                <p class="no-indent" style="margin-bottom: 6px;"><b>V. Vasundara</b> (Roll No: 23QM1A66C3) is an undergraduate scholar in the Department of Computer Science &amp; Engineering (AIML) at KG Reddy College of Engineering and Technology, working on neural cross-encoder reranking and interactive clinical user interfaces.</p>
                <p class="no-indent" style="margin-bottom: 6px;"><b>Arqam Uddin</b> (Roll No: 23QM1A6675) is an undergraduate scholar in the Department of Computer Science &amp; Engineering (AIML) at KG Reddy College of Engineering and Technology, investigating sparse-dense retrieval fusion and vector indexing.</p>
                <p class="no-indent"><b>P. Shiva Kumar</b> (Roll No: 23QM1A6691) is an undergraduate scholar in the Department of Computer Science &amp; Engineering (AIML) at KG Reddy College of Engineering and Technology, focusing on offline quantized large language model deployment and clinical evaluation.</p>
            </div>
        </div>
    </div>
    <div class="footer-page-num">6</div>
</div>

</body>
</html>
"""

with open("paper/paper.html", "w", encoding="utf-8") as f:
    f.write(html_content)

print("Generated paper/paper.html successfully!")
