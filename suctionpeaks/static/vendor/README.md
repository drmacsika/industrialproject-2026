# Vendored files

The web viewer works without the internet, so the plotting library is kept here instead of being loaded from a CDN.

| File | What | Source | SHA-256 | Size |
|---|---|---|---|---|
| `plotly-2.35.2.min.js` | plotly.js 2.35.2, minified (the version the old viewer page loaded) | https://raw.githubusercontent.com/plotly/plotly.js/v2.35.2/dist/plotly.min.js (the official release tag v2.35.2) | `6d21266ce1bd7d9e5ab4e115989c70c20de0382fd973a8f26ab58619eba4d603` | 4,558,696 bytes |
| `LICENSE` | the MIT licence of plotly.js | https://raw.githubusercontent.com/plotly/plotly.js/v2.35.2/LICENSE | `67a26cf80f03ff388f26945dfc1f6caed1a0746ff43871190339b3aee49b94bb` | 1,078 bytes |

Downloaded once on 2026-11-12. Checks made on the download:

- The file starts with the banner `plotly.js v2.35.2 ... Licensed under the MIT license`.
- Its SHA-256 is the same as that of `plotly.min.js` in the npm package `plotly.js-dist-min@2.35.2`
  (https://registry.npmjs.org/plotly.js-dist-min/-/plotly.js-dist-min-2.35.2.tgz). The package itself matched the
  registry's integrity value `sha512-oWDTf2kYOmTtEw3epeeSBdfH/H3OSktF0suST9oI6fIgKfbyd4MT7TPh8+CVzdHYllYon24Q0HI1hZjOnLqk6g==`.
- The banner mentions `plotly.min.js.LICENSE.txt`; that file is not published at the release tag (the request
  returned 404), so only the MIT `LICENSE` above is included.

To check the file again:

    shasum -a 256 "suctionpeaks/static/vendor/plotly-2.35.2.min.js"

Do not edit these files. To change the version, download the new release, check it the same way, and update this table.
