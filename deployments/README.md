# Where Food Optimizer runs

| What people use | Where it lives | How it is released |
|---|---|---|
| Web app | `app.py` and the files beside it | Streamlit, from the `stable` branch |
| Mac app | `desktop/` | Signed DMG on the GitHub release page |
| Windows app | `desktop/windows/` | Installer on the GitHub release page |
| Claude Desktop | `python-package/` | People's setups download it from `main`, so this folder must not move |
| Excel | `deployments/excel/` | GitHub Pages, from the `excel-site` workflow. Not published yet |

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

**Publishing.** `manifest.xml` is the file people upload; it points at `https://thomasat.github.io/food_opt/excel/`.
Run the `excel-site` workflow by hand on `main` with **publish** ticked. GitHub Pages must be on first
(Settings > Pages > Source: GitHub Actions), which needs a repository admin. People get the new version the next time they
open the panel; they upload `manifest.xml` again only if that file changed.

Tests use a stand-in for Excel (`tests/fake-excel.js`). When real Excel refuses something the stand-in allowed,
teach the stand-in first.
