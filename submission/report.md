---
candidate_name: "AYUSHI MANJHI"
github_repo: "https://github.com/ayuu1008/FIPL-Winter-Assessment26-27-AYUSHIMANJHI-"

llm_models: ["Google Gemini gemini-3.5-flash-lite (solvability, clarity, module routing, technical triage, grounded solutions)"]                # 
embedding_model: "NONE"           
retrieval: "Hybrid BM25 + token overlap + exact error-code boost, top 4 tickets + 2 module notes"                 # one line, e.g. "BM25 + vector search, top 5"
storage: ["JSON files (.index_cache.json)"]                   
extensions_built: []         
avg_cost_usd_per_ticket: 0.0006
p95_latency_seconds: 5.35
---
# Report

## 1. Summary

* This Support ticket triage and the resolution asistant which will search the  past_tickets.json and 5 module rule books to analyze the new ticket.
*  It  decide the raise ticket  will be solved by intrgrated llm or need the developer team ,the syetem will also  check information provided in the ticket is sufficeint  if not then ai provid ea sample form for the user to raise the ticket 
*  The most imp module is (access_control.py) and exact error-code hybrid retrieval. 

## 2. Architecture

```mermaid
flowchart LR
    A[New Ticket] --> B[HybridRetriever]
    B --> C[Top 4 Tickets + 2 Rules]
    C --> D[Gemini 3.5-flash-lite]
    D --> E[Schema & Citation Check]
    E --> F[RBAC Filter]
    F --> G[Role Output]
```




- Flow of Ticket T-20001

1. T-20001 (bank statement upload error FIN-BANK-014) comes into pipeline.
2. retriever.py will catch FIN-BANK-014 using regex and brings old ticket T-10029 and MOD-FINANCE to the top.
3. pipeline.py will send  the ticket and retrieved docs to gemini-3.5-flash-lite which will returns solvable=true, clear=true, and requires_technical_team=true with thew help of Pydantic schema.
4. Next, the code will again check that T-10029 is  retrieved ID and not hallucinated.
5. then access_control.py will show  the technical database fix only to the assigned developer, and  safe summary to client only.



## 3. How it decides
1. R1 (WILL AI HANDLE OR NOT ) In pipeline.py, Gemini will compares the ticket with retrieved past tickets and module rules. If issue is in ERP workflow, config, or a known bug then system will print solvable_by_ai = true. If  in ticket user asked for the new custom feature, training, or hardware help is then it will show  false.
2. R2 (Is the ticket clear or not): The system will checks the  basic details like bill number, sample file, error code, or price list name are given  or not  If not it will show  is_clear = false, and  missing_information list will be generated  and AI give  a suggested_rewrite template.
3. R4 (Does it need developer or not): If to fix the issue require  clearing a database lock, backend patch, or server change then it will  set requires_technical_team = true. If it solved by  UI setting, CSV format fix, or manager/functional approval then  sets false.
4. R5 (Who sees what Ã¢â‚¬â€ Code Security): solution/access_control.py , render_ticket_view() function will completely ignores any  text written inside the ticket (like "I am a developer"). It will only checks the CLI --role, --user, and --assigned-to flags, and reveals technical_solution only when both role == "developer" and user == assigned_to match.

## 4. Finding the right sources

1. solution/retriever.py will cle
an and tokenizes all 65 documents (60 past tickets + 5 module notes) and save it  inside .index_cache.json.
2. For every new ticket, the system combines 3 scores and calculate a hybrid score : 45% BM25 score, 35% token overlap, and 20% exact error-code boost (when regex finds codes like FIN-BANK-014).
3. The top 4 past tickets and top 2 module notes are sended  to the LLM.
== Why this approach, not a simpler one: Plain keyword search or pure BM25 misses exact error codes and short queries, while vector embeddings add an extra model and API cost. This hybrid formula catches both exact error codes and context quickly with zero embedding cost.

## 5. Techniques and why

|               Technique                        |     Simpler option         |             Why I chose it   | Evidence / Impact |
|1. Hybrid Retrieval (BM25 + Overlap + Code Boost) | Only BM25 / Keyword search | To boost exact error codes without needing any embedding model | `citation_hit_rate = 0.9333` (`T-20001` matched `T-10029`) |
|2. Pydantic Structured Schema (`schemas.py`)      |   Free-form text output    | To keep public summary and developer fix strictly separate | 100% valid JSON across all 20 tickets |
| 3.Code-level Citation Verification (`pipeline.py`)| Trusting LLM citations directly | To filter out fake or hallucinated source IDs | 0 fake citations on `practice_tickets` |
|4.  Deterministic RBAC (`access_control.py`) | Prompt-based access rules | To prevent developer secrets from leaking via prompt injection | `T-20001` & `T-20004` hide tech fix from clients |
|5. Exponential Backoff Retry (`_call_with_retry`) | Single API call | To handle free-tier 15 RPM rate limits (`429`) without failure | 20/20 tickets completed without crash |

## 6. Results

| Metric | Score |
| :--- | :--- |
| solvability_accuracy | 0.85 |
| clarity_f1 | 0.625 |
| technical_routing_f1 | 1.0 |
| citation_hit_rate | 0.9333 |
| avg_cost_usd_per_ticket | 0.0006 |


**--3 Error Tickets Analysis:**

1. T-20005: Gold label was solvable=true, clear=false, but my system predicted solvable=false and missed T-10047. because the user didn't give the  sample file and SKU, the LLM treated this  incomplete info as out-of-scope.
--  Fix: Add the rule in prompt so when sample/SKU is missing, it keeps is_clear=false but sets solvable_by_ai=true and shares mapping steps from T-10047.
2. T-20008: Gold label was solvable=true, clear=false, but the system predicted solvable=false. But the system captured the MOD-SALES properly but rejected the ticket because the price list name was missing.
-- Fix: Instead of rejecting incomplete config tickets, keep solvable_by_ai=true and give price-list date check steps from MOD-SALES.
3. T-20019: Gold label was solvable=true, clear=true, but the system set both  as false. AS there is  no exact matching ticket in KB, the LLM is overcaused . 
--Fix: For valid ERP inventory reconciliation issues  even if KB has no match  return a low-confidence diagnostic checklistx.

## 7. Limitations and next steps

1. Limitations: Sometimes the system treats valid but incomplete tickets (like T-20005, T-20008) as out-of-scope and rejects them, because of that clarity_f1 (0.625) is lowered . Also because of free-tier rate limits (15 RPM), batch runs hits  retry waits (T-20020 took 49.2s).
2. Assumptions: When there is no  exact policy written in the module notes (like branch-specific defaults), the system escalates to the functional team instaed guessing.

