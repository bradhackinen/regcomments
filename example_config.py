import os
# from pathlib import Path
# from inflection import underscore

project_dir = os.path.dirname(os.path.abspath(__file__))

# Main data locations
index_dir = '/path/to/regcomments_data/index'
meta_dir = '/path/to/regcomments_data/meta'
content_dir = '/path/to/regcomments_data/content'
parsed_dir = '/path/to/regcomments_data/parsed'
paragraphs_dir = '/path/to/regcomments_data/paragraphs'
db_file = '/path/to/regcomments_data/regcomments.db'
commenters_dir = '/path/to/regcomments_data/commenters'


# Regulations.gov api
keys = [
                # Put your regulations.gov api key here
        ]

api_delay = 0.5

# SEC scraper
scraper_delay = 0.1



# TIKA parser
tika_server_jar = '/path/to/tika-server-1.26.jar'
tika_server_port = 9997
tika_n_workers = 5 # Note: OCR takes up to 4x threads per worker
tika_timeout = 10*60 # Some OCR tasks take a long time...
format_priority = ['txt','docx','doc','rtf','wpd','htm','pdf','tif','png']
min_parse_score = -7 # Min bigram scores (-7 is terrible, -6 is bad, >= -4 is very good)
ocr_pdf_score = -6


# Path to Jones (2004) bigram frequencies txt file
jones_bigrams_path = '/path/to/Jones2004_Bigram.txt'


# Paragraph extraction
label_colors = {
                'body':'#000000',
                'intro':'#8888FF',
                'closing':'#88FF88',
                'other':'#CCCCCC'
                }

# Define which fields from the document of comment attributes should be included in the db
db_document_fields = [
                'title',
                'receive_date',
                'posted_date',
                ]

db_comment_fields = [
                'title',
                'first_name',
                'last_name',
                'organization',
                'gov_agency',
                'gov_agency_type',
                'country',
                'state_province_region',
                'city',
                'zip',
                'posted_date',
                'receive_date',
                'postmark_date',
                'subtype'
                ]



# Default settings for pytorch org extractor model
org_extractor_args = {
                'model_name':'roberta-large',
                'batch_size':128,
                'num_workers':4,
                }

org_extractor_training_args = {
                'max_epochs':1,
                'batch_size':1, # Small batch size seems to yield a more accurate model
                'print_match_warnings':False,
                'lr':5e-6,
                'n_train':20000,
                'n_test':1000,
                }

comment_classifier_args = {
                'model_name':'roberta-large',
                'batch_size':128,
                'num_workers':4,
                'labels':['organization','member','individual','expert','politician','unknown']
                }

comment_classifier_training_args = {
                'max_epochs':1,
                'batch_size':1,
                'lr':5e-6,
                'n_train':30000,
                'n_test':5000,
                'oversample':True,
                }

org_classifier_args = {
                'model_name':'roberta-large',
                'batch_size':128,
                'num_workers':4,
                'labels':list('BAUPNLGOX'),
                }

org_classifier_training_args = {
                'max_epochs':1,
                'batch_size':1,
                'lr':5e-6,
                'n_train':40000,
                'n_test':1000,
                'oversample':False,
                }


org_role_classifier_args = {
                'model_name':'roberta-large',
                'batch_size':128,
                'num_workers':4,
                'labels':['author','affiliated','mentioned','recipient','invalid'],
                }

org_role_classifier_training_args = {
                'max_epochs':1,
                'batch_size':1,
                'lr':5e-6,
                'n_train':30000,
                'n_test':5000,
                'oversample':True,
                }


# Path to a nama similarity model (only used to test the org extractor)
nama_model_path = '/path/to/nama-256.bin'


# Open AI api key
openai_key = ''
