import os
from pathlib import Path
import pandas as pd

from regcomments.org_extraction.code.org_extractor import cleanText
from regcomments.config import project_dir


def score_results(df):
    scores = {}

    scores['TP'] = df['TP_strings'].apply(len).sum()
    scores['FN'] = df['FN_strings'].apply(len).sum()
    scores['FP'] = df['FP_strings'].apply(len).sum()

    scores['precision'] = scores['TP'] / (scores['TP'] + scores['FP'])
    scores['recall'] = scores['TP'] / (scores['TP'] + scores['FN'])

    scores['f1'] = 2*(scores['precision']*scores['recall'])/(scores['precision'] + scores['recall'])

    scores['perfect'] = (df['org_strings'] == df['extracted']).mean()

    return scores


def test_extractor(extractor_model,test_file,device='cpu'):
    print(f'Testing extractor on {test_file}')
    test_df = pd.read_csv(test_file)

    test_df['org_strings'] = [{cleanText(m) for m in matches.split('\n') if m.strip()}
                              if pd.notnull(matches) else set()
                              for matches in test_df['org_strings']]

    if extractor_model.hparams.append_string_source:
        test_df['string'] = test_df['source'] + ' [SEP] ' + test_df['string']

    results_df = pd.DataFrame(list(extractor_model.extract(test_df['string'],get_entropy=True,device=device)))
    results_df['extracted'] = results_df['extracted'].apply(set)

    test_df = pd.concat([test_df,results_df[['extracted','entropy']]],axis=1)

    test_df['TP_strings'] = [m & r for m,r in test_df[['org_strings','extracted']].values]
    test_df['FN_strings'] = [m - r for m,r in test_df[['org_strings','extracted']].values]
    test_df['FP_strings'] = [r - m for m,r in test_df[['org_strings','extracted']].values]

    scores_df = test_df.groupby('source').apply(lambda df: pd.Series(score_results(df)))
    scores_df.loc['all',:] = pd.Series(score_results(test_df))

    for c in ['TP','FN','FP']:
        scores_df[c] = scores_df[c].astype(int)
    for c in ['precision','recall','f1','perfect']:
        scores_df[c] = scores_df[c].round(2)

    print('Test Scores:')
    print(scores_df)

    review_dir = Path(project_dir)/'org_extraction'/'review'
    if not os.path.isdir(review_dir):
        os.mkdir(review_dir)

    matches_file = review_dir/'test_matches.csv'
    print(f'Saving test results as {matches_file}')
    for c in ['org_strings','extracted','TP_strings','FN_strings','FP_strings']:
        test_df[c] = test_df[c].apply(lambda s:'\n'.join(sorted(s)))
    test_df.to_csv(matches_file,index=False)

    scores_file = review_dir/'test_scores.csv'
    print(f'Saving scores as {scores_file}')
    test_df.to_csv(scores_file)
