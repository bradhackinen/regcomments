# -------------------------------------------------------------------------------
# NAME:    Regulations.gov v4 API Interface
# PURPOSE: This module provides helper functions to access the Regulations.gov
#          v4 API
# API INFO: https://open.gsa.gov/api/regulationsgov/
# -------------------------------------------------------------------------------

from requests import Timeout, Session, ConnectionError
from requests.adapters import HTTPAdapter
from requests.packages.urllib3.util.retry import Retry
from datetime import datetime, timezone, timedelta
import pytz
from time import time, sleep
from tqdm import tqdm

import regcomments.config as config


class API_request_handler():
    _document_url = 'https://api.regulations.gov/v4/documents'
    _comment_url = 'https://api.regulations.gov/v4/comments'
    _docket_url = 'https://api.regulations.gov/v4/dockets'

    _MAX_PAGES = 20
    _MAX_PER_PAGE = 250

    _KEY_REFRESH_TIME = 60*60 + 10 # 1 hour + 10 seconds for key uses to refresh
    _MAX_USES_PER_KEY = 1000
    _TOO_MANY_REQUESTS_WAIT_TIME = 10*60

    _TIMEOUT = 12 #Seconds till request timesout
    _MAX_RETRIES = 3
    _RETRY_TIME = 60

    #Get API keys from config file
    def __init__(self, keys=None, api_delay=None,show_pbar=True):
        if keys is None:
            keys = config.keys
            if len(keys) < 1:
                raise ValueError('No API keys in config file')

        if api_delay is None:
            self.api_delay = config.api_delay
        else:
            self.api_delay = api_delay

        self.key_use_times = {key:[] for key in keys}
        self.show_pbar = show_pbar

    def _key_priority(self,key):
        use_times = self.key_use_times[key]
        if use_times:
            return (len(use_times),sum(use_times))
        else:
            return (0,0)

    def _use_key(self):
        # update key use times (drop uses that have been refreshed)
        for key,use_times in self.key_use_times.items():
            now = time()
            self.key_use_times[key] = [t for t in use_times if (t + self._KEY_REFRESH_TIME > now)]

        # Find the least-used key
        key = sorted(self.key_use_times.keys(),key=self._key_priority)[0]
        use_times = self.key_use_times[key]

        # Check if key has uses remaining
        if len(use_times) >= self._MAX_USES_PER_KEY:

            # If not, wait until the next use is available
            wait_time = int(min(use_times) + self._KEY_REFRESH_TIME - time()) + 1

            self._wait(wait_time,pbar_desc='Waiting for API key refresh')

        # Add a use
        self.key_use_times[key].append(time())

        # print(f'Using {key} ({len(self.key_use_times[key])})')
        return key

    def _wait(self,seconds: int,pbar_desc='Waiting'):

        if self.show_pbar:
            for i in tqdm(range(seconds),desc=pbar_desc,delay=1.1):
                sleep(1)
        else:
            sleep(seconds)

    def _get_with_key(self, url, params=None):
        if not params:
            params = {}

        for i in range(self._MAX_RETRIES+1):

            sleep(self.api_delay)  # Artifical delay: API does not like requests coming in too quickly

            # Choose key with fewest recent requests and update uses
            key = self._use_key()

            params['api_key'] = key

            s = Session()
            s.mount('https://', HTTPAdapter(max_retries=Retry(total=5, backoff_factor=0.5)))
            try:
                response = s.get(url, params=params, timeout=self._TIMEOUT)

                if response.status_code == 200:
                    return response

                elif response.status_code == 429:
                    # API rate limit hit. Keys may have already been used before starting this script.
                    print(f'429 TOO MANY REQUESTS: waiting {self._TOO_MANY_REQUESTS_WAIT_TIME/60:.1f} min to retry')
                    self._wait(self._TOO_MANY_REQUESTS_WAIT_TIME)

                    # Restart retry count with recursive call
                    return self._get_with_key(url,params)

                elif response.status_code == 403:
                    print(f'403 INVALID API KEY: Dropping key {key}')
                    del self.key_use_times[key]
                    if self.key_use_times:
                        print(f'{len(self.key_use_times)} keys remaining')
                    else:
                        raise RuntimeError('No valid keys remaining')

                else:
                    print(f'ERROR {response.status_code} ({self._MAX_RETRIES-i} retries remaining.)')
                    if i < self._MAX_RETRIES:
                        print(f'Waiting {self._RETRY_TIME} seconds to retry')
                        self._wait(self._RETRY_TIME)

            except Timeout:
                print(f'408 REQUEST TIMEOUT: waiting ({self._MAX_RETRIES-i} retries remaining.)')
                if i < self._MAX_RETRIES:
                    print(f'Waiting {self._RETRY_TIME} seconds to retry')
                    self._wait(self._RETRY_TIME)
                    continue

            except ConnectionError:
                print(f'503 CONNECTION ERROR: waiting ({self._MAX_RETRIES-i} retries remaining.)')
                if i < self._MAX_RETRIES:
                    print(f'Waiting {self._RETRY_TIME} seconds to retry')
                    self._wait(self._RETRY_TIME)
                    continue

        raise ConnectionError(f'\nGet failed for:\n\t{url=}\n\t{params=}\n\t{self._MAX_RETRIES=}\n\t{self._RETRY_TIME=}')

    def _iter_search_results(self, url, params=None):

        if url == 'dockets':
            url = self._docket_url
        elif url == 'documents':
            url = self._document_url
        elif url == 'comments':
            url = self._comment_url

        if not params:
            params = {}

        l_bound = params.get('filter[lastModifiedDate][ge]','0001-01-01 00:00:00')
        page_count = 1
        i = 0
        est_total_results = 0
        while True:
            params['filter[lastModifiedDate][ge]'] = l_bound
            params['page[number]'] = page_count
            params['page[size]'] = self._MAX_PER_PAGE
            params['sort'] = 'lastModifiedDate'

            response = self._get_with_key(url,params)

            results = response.json()['data']
            meta = response.json()['meta']

            est_total_results = max(est_total_results,meta['totalElements'])

            for result in results:
                yield result,i,est_total_results
                i += 1

            if (len(results) == self._MAX_PER_PAGE) and (page_count == self._MAX_PAGES):
                # We have collected the maximum number of results available with this query
                # Need to update l_bound and search for more recent results.

                last_modified = results[-1]['attributes']['lastModifiedDate']

                # The API returns datetimes in utc zero timezone ...
                # But expects search queries in EST (!!!)
                # See: https://open.gsa.gov/api/regulationsgov/#searching-for-comments-1

                # Convert to EST (America/New_York) timezone
                last_modified_EST = datetime.strptime(last_modified,'%Y-%m-%dT%H:%M:%Sz') \
                                            .replace(tzinfo=timezone.utc) \
                                            .astimezone(tz=pytz.timezone('America/New_York')) \
                                            .strftime('%Y-%m-%d %H:%M:%S')

                if last_modified_EST == l_bound:
                    # There are more results with this timestamp than an be retreived from the API
                    # Advance l_bound by one second and continue
                    print(f'Warning: Number of results at {l_bound} exceeds pagination limit.')
                    print(f'Only first {self._MAX_PAGES*self._MAX_PER_PAGE} results with this modified time will be retrieved.')

                    t = datetime.strptime(l_bound,'%Y-%m-%dT%H:%M:%Sz')
                    t = t + timedelta(seconds=1)
                    l_bound = t.strftime('%Y-%m-%d %H:%M:%S')

                else:
                    l_bound = last_modified_EST

                page_count = 1
                continue

            elif len(results) < self._MAX_PER_PAGE:   # Last page is not full item is done
                if i < est_total_results:
                    print(f'Warning: Retrieved only {i}/{est_total_results} estimated total results')
                    print(f'{est_total_results-i}/{est_total_results} results may have been missed')

                break

            page_count += 1

    def search(self, url, params=None, pbar_desc=None):
        if not params:
            params = {}

        search_results = self._iter_search_results(url,params)

        if self.show_pbar:
            with tqdm(desc=pbar_desc,delay=0.01) as pbar:
                for result,i,total in search_results:
                    pbar.total = total
                    pbar.update()
                    yield result
        else:
            for result,i,total in search_results:
                yield result

    def get(self,url,id):
        if url == 'docket':
            url = self._docket_url
            params = {}
        elif url == 'document':
            url = self._document_url
            params = {'include': 'attachments'}
        elif url == 'comment':
            url = self._comment_url
            params = {'include': 'attachments'}

        result = self._get_with_key(f'{url}/{id}',params)

        return result.json()
