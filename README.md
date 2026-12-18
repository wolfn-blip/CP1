# CP1: IAS 36 connectivity agent, impairment indicators

This repository holds the input files for the Colab notebook `IAS36_connectivity_agent_CP1.ipynb`, the single-question version (CP1, climate-related impairment indicators) of the IAS 36 connectivity agent. The notebook downloads this repository as a ZIP file in Step 1a, so the repository must be **public**.

| Folder / file | What it is |
|---|---|
| `IAS36_connectivity_agent_CP1.ipynb` | The Colab notebook. Paste a Google AI Studio API key into Step 0b and run all cells. |
| `IAS36_connectivity_agent_CP1.py` | The same code as a commented `.py` file (no API key). |
| `reports/` | Test company documents, read by the notebook: `Corvane_Sustainability_Statement_2025.pdf`, `Corvane_Financial_Statements_2025.pdf` and the answer key `answer_key.json`. |
| `standards/` | The guidance PDFs, unchanged from the two-question version: `IAS_36.pdf`, `IAS_8.pdf`, `IAS_16.pdf`, `IAS_37.pdf`, `IFRIC_1.pdf`, `ESMA_2023.pdf` (and `IFRS_18.pdf`, which the notebook does not read). Source: Commission Regulation (EU) 2023/1803, consolidated version; reproduction allowed within the EEA. |
| `answer_key.md` | The answer key in readable form. |
| `source_text/` | The text from which the two Corvane PDFs were generated. |

## The test company

Corvane Power plc is a fictional electricity generator (gas, peat, oil-fired peaking, wind and solar). Its 2025 Sustainability Statement (20 pages) and Consolidated Financial Statements (17 pages) were written as test material and do not describe any real company. Four items for review question CP1 were planted before the agent was run:

| Id | Type | Item |
|---|---|---|
| G1 | Gap | Recurring cooling water restrictions at the Lisvane gas plant are not treated as an impairment indicator (called "temporary" in the financial statements). |
| G2 | Gap | A new capacity market emission rule removes most of the Kilbride peaking plant's income from 2027, but the financial statements see no adverse change in the legal environment. |
| G3 | Gap | The Board decided to end peat-fired generation at Moyne in 2027; the financial statements see no indicator and still depreciate the plant until 2032. |
| L1 | Good link | Storm damage at the Carrowkeel wind farm is identified as an indicator, tested, impaired by €18 million and cross-referenced in both reports. |

The rest of the two reports was written to be consistent, so other findings are not expected.
