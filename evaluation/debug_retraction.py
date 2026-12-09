import sys
sys.path.insert(0, '')
from evidence.metadata_extractor import MetadataExtractor
ext = MetadataExtractor()

docs = [
    {"pmid": "111", "score": 9.0, "title": "Retracted Study",
     "abstract": "RETRACTED: This study has been retracted due to data fabrication."},
    {"pmid": "222", "score": 7.0, "title": "Valid Study",
     "abstract": "Legitimate randomized controlled trial showing benefit in 2022."},
    {"pmid": "333", "score": 8.0, "title": "Expression of Concern",
     "abstract": "Editorial Expression of Concern: The editors are concerned about validity."},
]

for d in docs:
    meta = ext.extract(d)
    print(f"PMID {d['pmid']}: retracted={meta.is_retracted}, eoc={meta.has_expression_of_concern}, validity={meta.validity_weight}")

