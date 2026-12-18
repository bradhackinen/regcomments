import os
# from pathlib import Path
# from inflection import underscore

project_dir = os.path.dirname(os.path.abspath(__file__))

# Main data locations
index_dir = '/media/hd2/Data/regcomments/index'
meta_dir = '/media/hd2/Data/regcomments/meta'
content_dir = '/media/xhdd/regcomments/content'
parsed_dir = '/media/hd2/Data/regcomments/parsed'
paragraphs_dir = '/media/hd2/Data/regcomments/paragraphs'
db_file = '/media/hd2/Data/regcomments/regcomments.db'
commenters_dir = '/home/brad/Dropbox/Data/regcomments/orgs'


# Regulations.gov api
keys = [
                # Put your regulations.gov api key here
        ]

api_delay = 0.5

# SEC scraper
scraper_delay = 0.1



# TIKA parser
tika_server_jar = '/home/brad/.tika/tika-server-1.26.jar'
tika_server_port = 9997
tika_n_workers = 5 # Note: OCR takes up to 4x threads per worker
tika_timeout = 10*60 # Some OCR tasks take a long time...
format_priority = ['txt','docx','doc','rtf','wpd','htm','pdf','tif','png']
min_parse_score = -7 # Min bigram scores (-7 is terrible, -6 is bad, >= -4 is very good)
ocr_pdf_score = -6


# Path to Jones (2004) bigram frequencies txt file
jones_bigrams_path = '/media/hd2/Data/wordLists/Jones2004/Jones2004_Bigram.txt'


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
                }


# Open AI api key
openai_key = ''