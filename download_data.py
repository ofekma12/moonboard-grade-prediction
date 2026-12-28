# downloads the MoonBoard 2016 problems (about 42 MB) into data/
# source: https://github.com/e-sr/moonboard (GPL-3.0), pinned to one commit so results stay reproducible
import os
import urllib.request

URL = ('https://raw.githubusercontent.com/e-sr/moonboard/'
       'ccd78f587ab189acea6dd7ce8a6d4f086f65db69/problems/fetch/moonboard_problems_setup_2016.json')
TARGET = os.path.join('data', 'moonboard_problems_2016.json')

os.makedirs('data', exist_ok=True)
if os.path.exists(TARGET):
    print('already downloaded:', TARGET)
else:
    print('downloading...')
    urllib.request.urlretrieve(URL, TARGET)
    print('saved', TARGET)
