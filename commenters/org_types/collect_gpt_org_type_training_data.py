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

save_dir = Path(config.commenters_dir)/'gpt4_org_types'

os.makedirs(save_dir,exist_ok=True)


model = 'gpt-4-1106-preview'
sample_size = 1000
sample_mode = 'top' # Can be "random" or "top"


def get_prompt(comment_id,org_name):

    comment_string = build_comment_string(comment_id)
    
    return f'''
The goal of this task is to classify an organization that has submitted a comment to a U.S. federal agency.

The organization should be classified into one of the following categories:

CATEGORIES:

B: "Businesses and Service Providers", including:
    - Corporations
    - Small Businesses
    - Banks
    - Utility Companies
    - Universities
    - Hospitals
    - Transit Systems

A: "Businesses Associations and Allies", including:
    - Trade Associations
    - Industry funded Think Tanks and Institutes
    - Business advocacy groups
    - Chambers of Commerce
    - Industry funded astroturf campaigns

U: "Labor Unions", including:
    - Labor Unions
    - Employee Associations

P: "Professional Associations", including:
    - Medical Associations
    - Bar Associations
    - Engineering Associations
    - Other Professional Associations

N: "Nonprofit Foundations and Advocacy Groups", including:
    - Independent Philanthropic and Charitable Foundations
    - Non-business Think Tanks and Research Organizations
    - Religious Organizations
    - Scientific and Academic Organizations
    - Museums and Cultural Institutions
    - Ideological Advocacy Groups
    - Consumer Advocacy Groups
    - Civil Rights Organizations
    - Social Justice Organizations
    - Advocacy Groups for marginalized communities
    - Environmental nonprofits
    - Conservation Organizations
    - Animal Rights Organizations
    - Gun Rights/Gun Control Organizations
    - Pro-Life/Pro-Choice Organizations
    - LGBTQ+ Advocacy Organizations
    - Social Clubs
    - Student Groups
    - Local Community Organizations

L: "Advocates for hire", including:
    - Lobbying Firms
    - Public Relations Firms
    - Lawyers and Law Firms
    - Consulting Firms

G: "Government and Elected Politicians", including:
    - Federal Agencies
    - Members of Congress
    - State Governments, Governors, and State Legislators
    - Local Governments, Mayors, and City Councils
    - Tribal Governments
    
O: "Other"
    - The organization does not fit into any of the above categories

X: "Not an Organization":
    - The selected string is not an organization


COMMENT TEXT:
{comment_string}

ORGANIZATION NAME: {org_name}

INSTRUCTIONS:

First, use the comment text and organization name above to learn about the organization.

Next, Describe the organization in 10 words or less.

Finally, classify the organization into one of the categories listed above. Print only the letter associated with the category.

No further explanation is required.
'''.strip()

org_type_dict = {'B':'Businesses and Service Providers',
                'A':'Businesses Associations and Allies',
                'U':'Labor Unions',
                'P':'Professional Associations',
                'N':'Nonprofit Foundations and Advocacy Groups',
                'L':'Advocates for hire',
                'G':'Government and Elected Politicians',
                'O':'Other',
                'X':'Not an Organization'}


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

existing = [org_string 
               for f in os.listdir(save_dir)
               for org_string in pd.read_csv(save_dir/f,na_filter=False)['org_string']]




org_strings_df = pd.read_sql_query('''
                        SELECT DISTINCT org_string,comments.comment_id,docket_id,posted_date
                        FROM comment_org_strings
                                   
                        INNER JOIN comments
                        ON (comments.comment_id == comment_org_strings.comment_id)                                      
                        ''',db)


if sample_mode == 'random':

    sample_df = (org_strings_df
                    [~org_strings_df['org_string'].isin(existing)]
                    .sample(frac=1)
                    .drop_duplicates('org_string')
                    .dropna()
                    .assign(
                        year=lambda df: df['posted_date'].str.slice(0,4).astype(int),
                        agency=lambda df: [s.split('-',1)[0] for s in df['comment_id']],
                        bin_count=lambda df: df.groupby(['agency','year'])['comment_id'].transform('count'),
                        sample_weight=lambda df: 1/np.log10(df['bin_count']+1))
                    .sample(sample_size,random_state=1,weights='sample_weight')
                    .reset_index(drop=True))

elif sample_mode == 'top':
        
        top_strings_df = (org_strings_df
                        .assign(count=1)
                        .sample(frac=1)
                        .groupby('org_string').agg({'count':'sum','comment_id':'first'})
                        .reset_index()
                        .sort_values('count',ascending=False))
    
        sample_df = (top_strings_df
                        [~top_strings_df['org_string'].isin(existing)]
                        .head(sample_size))

else:
    raise ValueError(f'Invalid sample_mode: {sample_mode}')


gpt_labels = []
for comment_id,org_string in tqdm(sample_df[['comment_id','org_string']].values,desc='Classifying Orgs'):

    # print(comment_id,org_string)  

    answer = classify_org_string(comment_id,org_string)

    gpt_labels.append(dict(
        comment_id=comment_id,
        org_string=org_string,
        answer=answer))

    
    # print(answer)


gpt_labels_df = pd.DataFrame(gpt_labels)

valid_types = 'BAUPNLGOX'
gpt_labels_df['org_type'] = [s.split()[-1] for s in gpt_labels_df['answer']]
gpt_labels_df['org_type'] = [t if t in valid_types else np.nan for t in gpt_labels_df['org_type']]

save_file = save_dir/f'gpt_labels_{sample_number:03}_{sample_mode}.csv'

print(f'Saving {len(gpt_labels_df)} labels to {save_file}')
gpt_labels_df.to_csv(save_file,index=False)


print(gpt_labels_df['org_type'].value_counts())

# gpt_labels_df.query('org_type=="G"')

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

