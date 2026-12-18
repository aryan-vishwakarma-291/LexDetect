# Legal Document Subtype Dataset Guide

## 1. Purpose of This Dataset

`dataset/legal_subtype_dataset.csv` is the dedicated training and evaluation dataset for **second-level legal document classification** in LexDetect.

- It is **completely separate** from `dataset/legal_dataset.csv` (which is used only by the Level-1 binary classifier: `Legal Document` vs. `Non-Legal Document`).
- Every row in this file represents a **legal document** (or substantial multi-paragraph legal excerpt) labeled with its specific legal document subcategory.
- Do **not** mix Non-Legal documents into this dataset.

> **Important:** Rows prefixed with `EXAMPLE_` are format placeholders only. Delete all `EXAMPLE_*` rows before training any model.

---

## 2. CSV Schema

| Column | Required | Description |
| --- | --- | --- |
| `doc_id` | Yes | Unique identifier for each row (e.g., `SUB_0001`, `SUB_0002`). Never reuse or duplicate an ID. |
| `group_id` | Yes | Identifier grouping related or derived samples (e.g., `GRP_0001`). Used for group-aware train/validation/test splitting. |
| `subtype` | Yes | Exact canonical label from the seven allowed categories listed below. |
| `text` | Yes | Full extracted document text (UTF-8). Wrap text containing commas, quotes, or newlines in standard CSV double quotes (`"`), escaping inner quotes as `""`. |
| `source_format` | Yes | Format/source from which the text was obtained (see Section 7). |

---

## 3. Target Categories (Exact Labels)

Use **exact spelling, capitalization, and spacing** for `subtype`:

1. **`Contract / Agreement`**
   - Bilateral or multilateral agreements establishing rights, obligations, services, employment, leases, NDAs, licensing, sales, loans, or settlements.
   - *Typical cues:* Parties, recitals ("WHEREAS"), mutual covenants, consideration, term/termination, governing law, signatures.
2. **`Affidavit`**
   - Sworn written statements of fact made voluntarily under oath or affirmation before an authorized officer or notary public.
   - *Typical cues:* Deponent/affiant identification, numbered factual statements, "solemnly affirm/swear", jurat ("Sworn and subscribed before me"), notary seal/signature.
3. **`Court Order`**
   - Formal rulings, decrees, judgments, injunctions, bail/stay orders, or directives issued by a judge, magistrate, or court/tribunal.
   - *Typical cues:* Case caption, court name, bench/judge details, procedural findings, dispositive command ("IT IS HEREBY ORDERED / ADJUDGED / DECREED").
4. **`Legal Notice`**
   - Formal pre-litigation or statutory notices sent by an advocate or party demanding action, payment, compliance, or cessation of conduct within a stated period.
   - *Typical cues:* "LEGAL NOTICE", sender/advocate details, recipient details, statement of grievance/breach, specific demand, deadline ("within 15/30 days"), warning of legal proceedings.
5. **`Petition`**
   - Formal written applications or pleadings submitted to a court or tribunal seeking judicial relief (e.g., writ petitions, civil/criminal petitions, appeals, review applications).
   - *Typical cues:* Court heading, Petitioner vs. Respondent caption, numbered facts/grounds, jurisdiction clause, "PRAYER" for relief, verification.
6. **`Power of Attorney`**
   - Legal instruments authorizing an agent/attorney-in-fact to act on behalf of a principal in financial, property, business, or legal matters (General or Special Power of Attorney).
   - *Typical cues:* Principal and Attorney-in-Fact identification, explicit grant/delegation of powers ("hereby appoint... as my true and lawful attorney"), scope, revocation/execution clauses.
7. **`Other Legal Document`**
   - Genuine legal documents that do **not** clearly belong to the six specific categories above (e.g., wills, trust deeds, property sale/gift deeds, statutes/acts, corporate board resolutions, bylaws, legal memorandums, or regulatory filings).

---

## 4. Labeling Guidelines

- **Label the primary instrument:** If a `Contract / Agreement` contains a short notice clause or dispute-resolution clause, it is still a `Contract / Agreement`—do not label it `Legal Notice` or `Court Order`.
- **Prefer real multi-paragraph text:** Avoid single short sentences; collect realistic full documents or substantial multi-paragraph excerpts.
- **Avoid guessing:** If a legal document does not clearly fit categories 1–6, assign `Other Legal Document`.
- **Keep labels exact:** Do not use abbreviations (like `POA` or `Contract`) or trailing spaces; always validate with `dataset/validate_subtype_dataset.py`.

---

## 5. Avoiding Duplicate Documents

- **Exact duplicates:** Never add the exact same text twice.
- **Near-duplicates:** Do not treat minor whitespace edits, header/footer stripping, or re-saved file formats as independent training samples.
- **Always validate:** Run `python dataset/validate_subtype_dataset.py` after adding new rows to catch exact and normalized-text duplicates.

---

## 6. Assigning `group_id` to Prevent Data Leakage

Assign the **same `group_id`** whenever multiple rows come from the same underlying document, template family, or legal matter—so future splitting (`StratifiedGroupKFold` / `GroupShuffleSplit`) keeps all related rows in the same split (Train, Validation, or Test):

- **Same document in multiple formats:** A digital PDF (`pdf`) and a scanned/OCR copy (`pdf_ocr`) of the same contract must share one `group_id`.
- **Multi-part chunks:** Long documents split into multiple excerpts must share the same `group_id`.
- **Same boilerplate template:** Multiple contracts filled from the exact same template with only names/dates changed should share one `group_id`.
- **Distinct independent documents:** Use a fresh unique `group_id` (e.g., `GRP_0042`) for each genuinely distinct document.

---

## 7. Recording `source_format`

Use one of these consistent lowercase values for `source_format`:

- `pdf` — Digital/selectable-text PDF extracted via `pdfplumber`.
- `pdf_ocr` — Scanned PDF extracted via OCR fallback.
- `docx` — Microsoft Word `.docx` document.
- `txt` — Plain `.txt` document.
- `image_ocr` — Image file (`.png`, `.jpg`, `.jpeg`) extracted via Tesseract OCR.
- `pasted_text` — Direct text input.
- `public_corpus` — Publicly released open legal dataset/corpus (specify origin externally in your notes if needed).

---

## 8. Handling Confidential and Personal Information (PII)

Before adding any real-world document to `dataset/legal_subtype_dataset.csv`:

1. **Remove or redact all PII:** Replace real person names, signatures, phone numbers, email addresses, street addresses, government IDs (SSN, Aadhaar, PAN, passport numbers), bank/account numbers, and case-identifying confidential details with neutral placeholders such as `[PARTY_A]`, `[PARTY_B]`, `[ADDRESS]`, `[ID_NUMBER]`, `[ACCOUNT_NUMBER]`, `[DATE]`.
2. **Respect confidentiality:** Never add privileged, NDA-protected, or non-public client documents without explicit authorization and full anonymization.
3. **Verify before committing:** Review new CSV entries to confirm no sensitive client information remains in the `text` column.

---

## 9. Validating the Dataset

Run the validation script from the project root after adding or editing rows:

```powershell
python dataset/validate_subtype_dataset.py
```

To require split-ready sample counts (strict mode) in CI or before training:

```powershell
python dataset/validate_subtype_dataset.py --strict
```
