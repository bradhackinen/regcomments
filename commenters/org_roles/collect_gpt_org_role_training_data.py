import os
from pathlib import Path
from argparse import ArgumentParser
import pandas as pd
import numpy as np
from tqdm import tqdm
from openai import OpenAI
from time import sleep
import sqlite3
from tenacity import retry, stop_after_delay, stop_after_attempt, wait_exponential

from regcomments import config
from regcomments.commenters.loaders import build_comment_string

db = sqlite3.connect(config.db_file)

client = OpenAI(api_key=config.openai_key)

save_dir = Path(config.commenters_dir)/'gpt4_org_roles'

os.makedirs(save_dir,exist_ok=True)


model = 'gpt-4-1106-preview'
sample_size = 1000


def get_prompt(comment_id,org_name):

    comment_string = build_comment_string(comment_id)
    
    return f'''
The goal of this task is to review selected names to identify organizations that authored comment letters submitted to a U.S. federal agency.

The name below should be classified into one of the following categories:

- "author": The comment can be inferred to represent the official views of this organization. This includes comments:
        - written by this organization
        - written on behalf of this organization
        - written by a leader or senior member of this organization
        - written by a subsidiary or part of this organization
- "affiliated": One of the authors is affiliated with this organization as a rank and file member or lower-level employee.
- "mentioned": This organization is only mentioned in the letter. This includes cases where the author endorses a separate comment written by the organization.
- "recipient": This organization is a recipient of the comment letter (including CC'd organizations).
- "invalid": The name is not a valid organization. This includes individual names, addresses, or uninterpretable strings.

COMMENT TEXT:
{comment_string}

ORGANIZATION NAME: {org_name}

INSTRUCTIONS:

First, use the comment text and organization name above to learn about the organization.

Next, Describe the role of the organization in the comment in 10 words or less.

Finally, classify the organization into one of the categories listed above. Print only the word associated with the category.

No further explanation is required.
'''.strip()



@retry(stop=stop_after_delay(10) | stop_after_attempt(5),
       wait=wait_exponential(multiplier=1, min=4, max=60))
def classify_org_string(comment_id,org_string):
    
    prompt = get_prompt(comment_id,org_string)

    response = client.chat.completions.create(
                messages=[{'role':'user','content':prompt}],
                model=model ,
                temperature=0,
                max_tokens=100)
    
    return response.choices[0].message.content

# Build sample


sample_number = len(os.listdir(save_dir))

existing = {(comment_id,org_string)
               for f in os.listdir(save_dir)
               for comment_id,org_string in pd.read_csv(save_dir/f,na_filter=False)[['comment_id','org_string']].values}


org_strings_df = pd.read_sql_query('''
                        SELECT DISTINCT org_string,comments.comment_id,docket_id,posted_date
                        FROM comment_org_strings
                                   
                        INNER JOIN comments
                        ON (comments.comment_id == comment_org_strings.comment_id)                                      
                        ''',db)


sample_df = (org_strings_df
                [[((comment_id,org_string) not in existing)
                  for comment_id,org_string in org_strings_df[['comment_id','org_string']].values]]
                .dropna()
                .assign(
                    year=lambda df: df['posted_date'].str.slice(0,4).astype(int),
                    agency=lambda df: [s.split('-',1)[0] for s in df['comment_id']],
                    bin_count=lambda df: df.groupby(['agency','year'])['comment_id'].transform('count'),
                    sample_weight=lambda df: 1/np.log10(df['bin_count']+1))
                .sample(sample_size,random_state=1,weights='sample_weight')
                .reset_index(drop=True))


gpt_labels = []
for comment_id,org_string in tqdm(sample_df[['comment_id','org_string']].values,desc='Classifying Orgs'):

    answer = classify_org_string(comment_id,org_string)

    gpt_labels.append(dict(
        comment_id=comment_id,
        org_string=org_string,
        answer=answer))

gpt_labels_df = pd.DataFrame(gpt_labels)

valid_types = ['author','recipient','mentioned','affiliated','invalid']
gpt_labels_df['org_type'] = [s.split()[-1] for s in gpt_labels_df['answer']]
gpt_labels_df['org_type'] = [t if t in valid_types else np.nan for t in gpt_labels_df['org_type']]

save_file = save_dir/f'gpt_labels_{sample_number:03}.csv'

print(f'Saving {len(gpt_labels_df)} labels to {save_file}')
gpt_labels_df.to_csv(save_file,index=False)


print(gpt_labels_df['org_type'].value_counts())

# gpt_labels_df.query('org_type=="mentioned"')
# gpt_labels_df.query('org_type=="affiliated"').sample(10)
# gpt_labels_df.query('org_type=="author"').sample(10)

# gpt_labels_df.query('org_type=="recipient"')


# classify_org_string('NHTSA-2010-0132-0019','American Trucking Associations')
# print(get_prompt('NHTSA-2010-0132-0019','American Trucking Associations'))

# gpt_labels_df.query('org_type=="X"')


# results_df.merge(manual_df)

# with open(Path(config.commenters_dir)/'org_prompt.004.md','r') as f:
#     base_prompt = f.read()
# comment_id = manual_df['comment_id'].sample(1).values[0]
# input_text = build_org_comment_string(comment_id)
# print(build_org_comment_string(comment_id))

# comment_id = 'FAA-2013-0413-0003'
# comment_id = sample_df.sample(1)['comment_id'].values[0]
# get_orgs(comment_id,'gpt-4',verbose=True)

# get_orgs(comment_id,'gpt-3.5-turbo',verbose=True)




# # Useful test comments

# # Division of Children and Family Services
# # Nebraska Department of Health and Human Services
# comment_id = 'ACF-2007-0125-0052'

# # Tennessee Highway Safety Office
# comment_id = 'NHTSA-2021-0009-0003'

# # Sun Country Airlines - Technical Services
# comment_id = 'FAA-2008-0415-0005'

# # Multi-org comment with CC
# comment_id = 'NOAA-NMFS-2012-0176-0014'

# # Single org comment with CC
# comment_id = 'HUD-2007-0098-0016'

# # This one has CC'd orgs too, but they are actually signators
# comment_id = 'EPA-HQ-OPP-2006-0243-0004'



# get_orgs(comment_id,'gpt-4',verbose=True)

#Issue: context length too long for ACF-2013-0001-0191



# classify_org_string('CMS-2010-0082-0274','American Hospital Association')

# print(get_prompt('CMS-2010-0082-0274','American Hospital Association'))