import os
from pathlib import Path
from argparse import ArgumentParser
import pandas as pd
import numpy as np
import openai
from tqdm import tqdm
from openai.error import APIError,ServiceUnavailableError,RateLimitError
from time import sleep
import sqlite3

from regcomments import config
from regcomments.commenters.loaders import build_org_source_string

db = sqlite3.connect(config.db_file)

openai.api_key = config.openai_key
engine = 'gpt-4'

save_dir = Path(config.commenters_dir)/'gpt4_commenter_orgs'


base_prompt = '''
The following text comes from a comment letter submitted to a government regulator as part of the note-and-comment process for U.S. federal rulemaking.

INSTRUCTIONS:

First, please identify whether the comment is authored by an organization or an individual.

- Respond with "organization" if the letter is written on behalf of one or more organizations
- Respond with "individual" if the letter is written on behalf of an individual
- Only print one word.

Next, list all organizations affiliated with the author of the comment on separate lines.

- Use the most complete and unambigous version of each name.
- Do not include departments or divisions within an organization.
- IMPORTANT: Do not include CC'd organizations.

COMMENT TEXT:
'''


def get_orgs(comment_id,engine,verbose=True,wait_time=1):

    input_text = build_org_source_string(comment_id)

    if verbose:
        print(f'\nInput for {comment_id}:\n{input_text}\n')

    prompt = f'{base_prompt}\n\n{input_text}'.strip()
    
    try:
        result = openai.ChatCompletion.create(
                                            model=engine,
                                            messages=[{'role':'user','content':prompt}],
                                            temperature=0)
    except openai.error.InvalidRequestError as e:
        print(f'Invalid Request for {comment_id}:')
        print(e)
        return dict(comment_id=comment_id,
                input_text=input_text,
                comment_type='',
                orgs=''
                )
    
    except:
        for i in tqdm(range(wait_time),desc='Waiting for OpenAI server'):
            sleep(1)
        return get_orgs(comment_id,engine,verbose=False,wait_time=2**wait_time) 

    output = result['choices'][0]['message']['content'].strip()

    if verbose:
        print(f'\nOutput for {comment_id}:\n{output}\n')

    if '\n' in output:
        comment_type,orgs = output.split('\n',1)
    else:
        comment_type = output
        orgs = ''

    comment_type = comment_type.strip().lower()

    return dict(comment_id=comment_id,
                input_text=input_text,
                comment_type=comment_type,
                orgs=orgs,
                )

def main(n_batches,batch_size):

    existing_df = pd.concat([pd.read_csv(save_dir/f,na_filter=False) for f in os.listdir(save_dir)])

    sample_df = (pd.read_sql_query('''
                        SELECT DISTINCT comment_id,docket_id,posted_date
                        FROM comments
                        ''',db)
                    .groupby('docket_id').sample(1,random_state=1)
                    .dropna())

    sample_df[~sample_df['docket_id'].str.endswith('_FRDOC_0001')]

    sample_df = sample_df[~sample_df['comment_id'].isin(existing_df['comment_id'])]

    sample_df = (sample_df
                    .assign(
                        year=lambda df: df['posted_date'].str.slice(0,4).astype(int),
                        agency=lambda df: [s.split('-',1)[0] for s in df['comment_id']],
                        bin_count=lambda df: df.groupby(['agency','year'])['comment_id'].transform('count'),
                        sample_weight=lambda df: 1/np.log10(df['bin_count']+1))
                    .sample(n_batches*batch_size,random_state=1,weights='sample_weight')
                    .reset_index(drop=True))



    last_batch_no = max([int(f.rsplit('_',1)[1].split('.')[0]) for f in os.listdir(save_dir)])

    if not os.path.isdir(save_dir):
        os.makedirs(save_dir)

    for i in tqdm(range(n_batches),desc='Collecting GPT4 org labels'):
        b = last_batch_no + i + 1

        save_file = save_dir/f'gpt4_commenter_orgs_{b:03}.csv'

        if os.path.isfile(save_file):
            print(f'Found existing output for batch {b}')
            continue

        batch_df = sample_df.loc[i*batch_size:(i+1)*batch_size - 1]

        results = []
        for comment_id in tqdm(batch_df['comment_id'],desc=f'Batch {b} progress'):
            results.append(get_orgs(comment_id,engine,verbose=False))

        results_df = pd.DataFrame(results)

        results_df.to_csv(save_file,index=False)




parser = ArgumentParser()

parser.add_argument('--n_batches',type=int,default=100)
parser.add_argument('--batch_size',type=int,default=100)


args = parser.parse_args()

main(args.n_batches,args.batch_size)




# results_df.merge(manual_df)

# with open(Path(config.commenters_dir)/'org_prompt.004.md','r') as f:
#     base_prompt = f.read()
# comment_id = manual_df['comment_id'].sample(1).values[0]
# input_text = build_org_source_string(comment_id)
# print(build_org_source_string(comment_id))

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