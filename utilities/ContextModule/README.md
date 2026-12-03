# utilities/ContextModule

Word/text extraction and encoding utilities.

- `alto_text_extractor.py`: extracts textual content from ALTO XML.
- `xml_word_extraction.py`: extracts word boxes, confidences, line IDs, and page
  positions used by the word branch.
- `text_encoder.py`: AlephBERT-based text encoder utilities.

The word modality is enabled in the current
[architecture configuration](../../config/model_architecture.json).
Older runs may have used different modality settings.

## Historical OCR evaluation

The response identifies Kraken `5.3.1.dev56` in 100 inspected ALTO files.
The recognition checkpoint identifier is unavailable. The historical benchmark
used a glyph confidence threshold of 0.92 and an effective word threshold of
0.98. The current constants in [system.py](../../system.py) are 0.92 for glyphs
and 0.96 for ALTO strings. Record effective thresholds when reproducing a run.

The historical OCR robustness analysis changed automatically generated OCR with
character substitutions, spatial or reading-order reassignment, combined
errors, or evidence deletion at 25%, 50%, and 75%. Exact perturbation scripts
and run settings still need to be located before rerunning the analysis.

Role in the page workflow:

- Words are extracted from ALTO XML, not from the image tensor.
- `xml_word_extraction.py` filters by OCR confidence and optional Hebrew dictionary
  checks, keeps box/line/page metadata, and caps the word count.
- `models.word_branch` consumes the extracted word lists and metadata, groups or
  encodes text at line/word level, and returns word tokens plus a valid mask.
- Changes here affect training and projection runs that enable the word branch,
  including runs with the current defaults.
