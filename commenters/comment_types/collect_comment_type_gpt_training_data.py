import os
from pathlib import Path
from argparse import ArgumentParser
import pandas as pd
import numpy as np
from openai import OpenAI
from tqdm import tqdm
from time import sleep
import re
import sqlite3
from tenacity import retry, stop_after_delay, stop_after_attempt, wait_exponential

from regcomments import config
from regcomments.commenters.loaders import build_comment_string

db = sqlite3.connect(config.db_file)

client = OpenAI(api_key=config.openai_key)

save_dir = Path(config.commenters_dir)/'gpt4_comment_types'

os.makedirs(save_dir,exist_ok=True)

model = 'gpt-4-1106-preview'
sample_size = 1000

valid_types = ['organization','member','politician','expert','individual','unknown']

def get_prompt(comment_id):

    comment_text = build_comment_string(comment_id)
    
    return f'''
The following text comes from a comment letter submitted to a government regulator as part of the notice-and-comment process for U.S. federal rulemaking.

INSTRUCTIONS:

First, describe who authored the comment in 10 words or less.

Then, classify the comment as one of the following types:

- "organization" if the comment is written on behalf of one or more organizations such as a business, nonprofit, or government agency
- "member" if the comment is written by someone who represents themselves a rank and file member of an organization (for example, a union member, student at a school, nurse at a hospital, etc.)
- "politician" if the comment is written by a politician or political candidate (for example, a member of congress, state legislator, mayor, or candidate running in an election)
- "expert" if the comment is written by an independent expert in the field being regulated (for example, an academic, scientist, engineer, or doctor)
- "individual" if the comment is written by someone who is does not have a strong affiliation with an organization (sometimes described as a citizen or taxpayer)
- "unknown" if the comment type cannot be determined from the text

No further explanation is required.

COMMENT TEXT:
{comment_text}
'''.strip()




@retry(stop=stop_after_delay(10) | stop_after_attempt(5),
       wait=wait_exponential(multiplier=1, min=4, max=60))
def classify_comment(comment_id):

    prompt = get_prompt(comment_id)
    
    response = client.chat.completions.create(
                messages=[{'role':'user','content':prompt}],
                model='gpt-4-1106-preview',
                temperature=0,
                max_tokens=100,
            )
    
    return response.choices[0].message.content

existing = [comment_id 
               for f in os.listdir(save_dir)
               for comment_id in pd.read_csv(save_dir/f,na_filter=False)['comment_id']]

sample_number = len(os.listdir(save_dir))


comments_df = (pd.read_sql_query('''
                    SELECT DISTINCT comment_id,docket_id,posted_date
                    FROM comments
                    ''',db)
                # .groupby('docket_id').sample(1,random_state=1) #This was used for samples 000-039
                .dropna())

sample_df = (comments_df
                [~comments_df['comment_id'].isin(existing)]
                .assign(
                    year=lambda df: df['posted_date'].str.slice(0,4).astype(int),
                    agency=lambda df: [s.split('-',1)[0] for s in df['comment_id']],
                    bin_count=lambda df: df.groupby(['agency','year'])['comment_id'].transform('count'),
                    sample_weight=lambda df: 1/np.log10(df['bin_count']+1))
                .sample(sample_size,random_state=1,weights='sample_weight')
                .reset_index(drop=True))




gpt_labels = []
for comment_id in tqdm(sample_df['comment_id'],desc='Classifying comments'):

    answer = classify_comment(comment_id)

    gpt_labels.append(dict(
        comment_id=comment_id,
        answer=answer))

    # print(answer)




gpt_labels_df = pd.DataFrame(gpt_labels)

def get_label(answer):
    t = answer.split()[-1]
    t = t.lower()
    t = re.sub(r'[^\w]','',t)

    if t in valid_types:
        return t
    else:
        return np.nan

gpt_labels_df['comment_type'] = [get_label(a) for a in gpt_labels_df['answer']]

save_file = save_dir/f'gpt_labels_{sample_number:03}.csv'

print(f'Saving {len(gpt_labels_df)} labels to {save_file}')
gpt_labels_df.to_csv(save_file,index=False)


print(gpt_labels_df['comment_type'].value_counts(dropna=False))


# gpt_labels_df[gpt_labels_df['comment_type'].isna()]['answer'].values[:5]

# gpt_labels_df.query('comment_type=="expert"').sample(5)
# gpt_labels_df.query('comment_type=="member"')['answer'].values[:5]