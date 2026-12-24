# Where Food Optimizer runs

| What people use | Where it lives | How it is released |
|---|---|---|
| Web app | `app.py` and the files beside it | Streamlit, from the `stable` branch |
| Mac app | `desktop/` | Signed DMG on the GitHub release page |
| Windows app | `desktop/windows/` | Installer on the GitHub release page |
| Claude Desktop | `python-package/` | People's setups download it from `main`, so this folder must not move |
| Excel | `deployments/excel/` | A copy in the Food Intelligence Lab site's `excel/` folder. Not published yet |

## Excel

The algorithm runs inside Excel, on the computer. `src/python/project.py` turns the two sheets into calls to `egbo`
(from `python-package/`), and the panel writes the answers back. Nothing in the workbook is sent anywhere: the page's own rule
allows no other address, and `tests/privacy.test.mjs` checks every request. Needs Node 22 or newer.

```bash
cd deployments/excel
npm install && npm run setup                      # browser Python; again after a change in python-package/src/egbo
npx playwright install chromium webkit && npm test
npx office-addin-dev-certs@3.0.1 install          # once; a local certificate, asks for your password
npm start                                         # keep it running while you try it in Excel
```

In [Excel on the web](https://excel.cloud.microsoft): **Home > Add-ins > More Add-ins > My Add-ins > Manage My Add-ins >
Upload My Add-in** (or **Home > Add-ins > More Settings**), then choose `manifest.dev.xml`. A **Food Optimizer** button
appears on Home. If the browser asks to let the page reach this computer, allow it.

To remove it: delete the add-in in the same window, then run `npx office-addin-dev-certs@3.0.1 uninstall`.

**Publishing.** `manifest.xml` is the file people install; it points at `https://food-intelligence-lab.github.io/excel/`.
Changing that address means everyone has to install again. To publish, from `main` with the tests passing:

```bash
npm run setup && node scripts/build-site.mjs dist   # makes dist/excel
```

In [the site's repo](https://github.com/Food-Intelligence-Lab/Food-Intelligence-Lab.github.io), replace the `excel` folder with
`dist/excel` and open a pull request. It is live a few minutes after the merge. People get the new version the next time they
open the panel; they install again only if `manifest.xml` changed.

Tests use a stand-in for Excel (`tests/fake-excel.js`). When real Excel refuses something the stand-in allowed,
teach the stand-in first.
