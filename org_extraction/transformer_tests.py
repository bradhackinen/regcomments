# from transformers import CanineTokenizer, CanineModel, RobertaModel

from regcomments.org_extraction.code.org_extractor import OrgExtractor

#
# extractor = OrgExtractor(use_amp=True,train_batch_size=1,extract_batch_size=1,
#                             model_class=RobertaModel,model_name='roberta-large',max_len=1024)


extractor = OrgExtractor(use_amp=True,train_batch_size=1,extract_batch_size=1,device='cpu',newline_marker='?')


source_string = '''
a
b
Comment on FR Doc # 2019-08487
BODY 1:
We commend DoD for implementing Section 831 of the FY17 NDAA—clarifying that Performance-Based Payments (PBPs) are the preferred method of contract financing and that any contractor with a GAAP-compliant accounting system is eligible to receive PBPs. We believe, however, that three additional changes are necessary to implement the Congressional intent of opening PBPs to commercial contractors.
CLOSING:
Sincerely,
Neckah F Orgs
Michael F. Mason
Stacy M. Hadeka
Hogan Lovells U.S., LLC'''

org_strings = 'Hogan Lovells U.S., LLC'
# org_strings = 'Comment on FR Doc # 2019-08487'

# print(extractor.preprocess_string())

print(extractor.preprocess_matches(source_string,org_strings))

print(len(source_string))
