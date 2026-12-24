# Food Optimizer

[**Download Food Optimizer 0.10.0 for Mac**](https://github.com/thomasat/food_opt/releases/download/v0.10.0/FoodOptimizer-0.10.0.dmg) · [**Download Food Optimizer 0.10.0 for Windows**](https://github.com/thomasat/food_opt/releases/download/v0.10.0/FoodOptimizer-0.10.0-Windows.exe) · [**Use it in Claude**](#use-it-in-claude) · [**Use it in Excel**](#use-it-in-excel)

Food Optimizer helps food scientists explore ingredient compositions and process settings. Define what can vary, choose measurements and targets, then generate formulations to prepare and evaluate. The app uses recorded results to suggest what to try next.

## Install on your Mac

Requires **Apple silicon (M1 or newer)** and **macOS 13 Ventura or newer**. Check your Mac in **Apple menu → About This Mac**.

1. Download and open **FoodOptimizer-0.10.0.dmg**.
2. Drag **Food Optimizer** onto **Applications** in the window that opens.
3. Open **Applications**, then double-click **Food Optimizer**.
4. Keep the app open and stay connected to the internet while setup completes. The window shows progress.

First-time setup downloads about **1 GB** and needs about **6 GB of free space**. Setup time depends on your connection and computer. You can use the app offline afterward; a future update may need another download.

In Numbers, select the sheet tabs if workbook links do not open.

**Updating?** Quit Food Optimizer before replacing it in Applications. Your saved projects are kept.

## Install on Windows

[**Download FoodOptimizer-0.10.0-Windows.exe**](https://github.com/thomasat/food_opt/releases/download/v0.10.0/FoodOptimizer-0.10.0-Windows.exe)

Needs 64-bit Windows 10 (22H2) or Windows 11 and 2 GB free. Works offline.

## Use it in Claude

Chat with Claude, and Claude runs Food Optimizer for you. Needs the **Claude Desktop** app on a Mac (M1 or newer) or a Windows PC.

**Set up once**

1. Install [Claude Desktop](https://claude.ai/download) and sign in.
2. Open **Terminal** (Mac: press ⌘ Space, type *Terminal*) or **PowerShell** (Windows: open Start, type *PowerShell*).
3. Copy the command for your computer with the copy icon at the right of its box. Paste it in and press Return.

   **Mac**
   ```bash
   curl -LsSf https://raw.githubusercontent.com/thomasat/food_opt/main/python-package/setup/mac.sh | sh
   ```
   **Windows** has two. Run the first:
   ```powershell
   winget install --id astral-sh.uv -e --accept-source-agreements --accept-package-agreements
   ```
   Close PowerShell, open it again, and run the second:
   ```powershell
   uvx --python cpython-3.13-windows-x86_64-none --from "egbo[mcp] @ https://github.com/thomasat/food_opt/archive/refs/heads/main.zip#subdirectory=python-package" egbo-mcp --setup
   ```
   Text scrolls for several minutes. It's done when it says **Added Food Optimizer to Claude Desktop**.
4. Quit Claude and open it again. Mac: **Claude → Quit Claude**. Windows: **≡ → File → Exit** (closing the window isn't enough).

**Then chat**, for example: *Start a Food Optimizer project for oat yogurt: oat base 70–90 g, sugar 0–8 g. Score taste 1–9.*

Projects are saved in **Documents/EGBO**. Your chats, including recipes and scores, go to Anthropic; Claude's privacy settings control whether they're used for training.

Using Claude Code? See [these steps](python-package/README.md#claude-code).

## Use it in Excel

Get suggestions for what to make next, inside your own workbook. Your formulations and scores stay in your workbook, even if you uninstall the add-in.

Set up once. Updates are automatic. Choose where you use Excel:

<details><summary><b>Excel on a Mac</b></summary>

1. Quit Excel.
2. Press ⌘ Space, type *Terminal*, and press Return.
3. Copy this line, paste it into Terminal, and press Return. If your Mac asks for permission, click **Allow**.
   ```bash
   W=~/Library/Containers/com.microsoft.Excel/Data/Documents/wef; mkdir -p "$W" && curl -fsSL https://food-intelligence-lab.github.io/excel/manifest.xml -o "$W/FoodOptimizer-Excel.xml" && echo "Added Food Optimizer to Excel"
   ```
4. When it says **Added Food Optimizer to Excel**, open a workbook in Excel and click **Home → Add-ins → Food Optimizer**.

To uninstall, quit Excel and run this in Terminal:
```bash
rm ~/Library/Containers/com.microsoft.Excel/Data/Documents/wef/FoodOptimizer-Excel.xml
```
</details>

<details><summary><b>Excel on Windows</b></summary>

1. Close Excel.
2. Open Start, type *PowerShell*, and press Enter.
3. Copy this line, paste it into PowerShell, and press Enter.
   ```powershell
   $ErrorActionPreference="Stop"; $d="$env:APPDATA\FoodOptimizerExcel"; $f="$d\FoodOptimizer-Excel.xml"; $k="HKCU:\Software\Microsoft\Office\16.0\WEF\Developer"; New-Item -ItemType Directory -Force $d | Out-Null; Invoke-WebRequest https://food-intelligence-lab.github.io/excel/manifest.xml -OutFile $f -UseBasicParsing; if(-not (Test-Path $k)){ New-Item -Force $k | Out-Null }; Set-ItemProperty $k "ad892539-019b-4bc5-b361-1e878e4e9c4e" $f; "Added Food Optimizer to Excel"
   ```
4. When it says **Added Food Optimizer to Excel**, open a workbook in Excel and click **Home → Add-ins → Food Optimizer**.

To uninstall, close Excel and run this in PowerShell:
```powershell
rp HKCU:\Software\Microsoft\Office\16.0\WEF\Developer "ad892539-019b-4bc5-b361-1e878e4e9c4e"; rm -r "$env:APPDATA\FoodOptimizerExcel"
```
</details>

<details><summary><b>Excel in your browser</b></summary>

1. Right-click [this link](https://food-intelligence-lab.github.io/excel/manifest.xml) and save the file.
2. Open a workbook at [excel.cloud.microsoft](https://excel.cloud.microsoft).
3. Click **Home → Add-ins → More Add-ins → My Add-ins → Manage My Add-ins → Upload My Add-in**.
4. Choose the file you saved and click **Upload**.
5. Click **Food Optimizer** on the Home tab. If you don't see it, click **…** at the right end of the toolbar.

No **Upload My Add-in**? Your company may block it. Ask your IT team.

To uninstall, clear your browser's saved data for Microsoft's sites. You may need to sign in again.
</details>

## Start with the example

Choose **Open the burger example** to see how a project is set up. It opens **Example setup - plant-based burger** on **1 · Set up**. Its values are illustrative and it has no results; it shows calculations (Hydration water as 2.2 × the textured proteins, Remaining water as the rest), pre-mixes, a process setting, records and a formulation total.

To see real results, choose **Try the yogurt pilot**. It opens **Yogurt pilot - Round 6 to score** on **4 · Review**: a real yogurt-style pilot with 15 formulations scored and Round 6 made, waiting for its results. The pilot's data is public.

1. Go to **2 · Make a round** and open **Or upload results from a file**.
2. Choose **Browse files** and open **Round 6 results (pilot).xlsx**: it is already in your **FoodOptimizer** folder. Or choose **Download the pilot's Round 6 results**, then upload that file.
3. Review the imported values and choose **Save uploaded results**.
4. Open **3 · Results** for Round 6's ratings against their targets, then **4 · Review** for the best so far.
5. Under **What next?**, choose **Start Round 7**, then **Generate formulations** for the app's Round 7 suggestions, or **See the pilot's Rounds 7–10** to open **Yogurt pilot - all 10 Rounds**: what the pilot made next.

To try it again, choose **Manage project → Start this example over**. Your version is kept in **Saved copies**.

For your own project, generate formulations in **Make a round** and download the workbook. Use **Round overview** for the plan and **Results** for measurements; a Round with pre-mixes also has a **Preparation** sheet. Upload the completed workbook, review the imported values, and save the results. Editing the workbook alone does not update the app. You can also enter measurements directly in the app.

The included **Start Here.txt** explains installation and the first-round workflow.

## Review results

**Results** opens on the last Round's results: each formulation's **Overall score** and its ratings, each measurement's target in the header. Off-target ratings are orange above the target and purple below it; a new best is blue. **How the score is worked out** shows one formulation's points per attribute: each point off target costs a fixed part of its share (1/15 when ratings run 0–15). **View formulation** shows any recorded formulation's amounts and **% of formulation**; **All formulations** compares them all.

## How the Review works

The app has four tabs: **Set up**, **Make a round**, **Results** and **Review**. **4 · Review** shows measurements, not forecasts:

- **Best so far.** Every Overall score by Round, the best so far and each Round's average. 100 means every attribute on target.
- **Best vs targets.** The best formulation's rating for each attribute against its target.
- **Amounts in the 3 best formulations.** The ingredient amounts of the 3 highest-scoring formulations so far (more when the 3rd place is tied), against the allowed amounts.

Each score is a single tasting: each formulation is made once and rated once, so small differences may not be real. There is no stop rule; you decide when to stop. **Make a round** suggests the next formulations: a Gaussian process model fitted to the Overall scores picks the best bets to improve on the best so far, weighing how good they look and how unsure the model is. Its predictions are used to choose, not shown on screen.

**Limits.** Predictions assume your ingredients, suppliers and equipment behave as before. Best so far is one noisy maximum and tends to read high. The first 5 scored formulations come from a space-filling design, not the model.

## Ingredients, calculations and limits

Use **Lowest** and **Highest** to define allowed amounts or settings. Enter the same value in both cells to keep a value fixed. A **Calculation** calculates an ingredient amount—for example, `= 0.2 * (Tapioca starch + Xanthan gum)`. Choose **Edit calculation → Fill to total** for the ingredient that supplies the remaining amount. Existing `= rest` calculations remain supported. **Edit calculation** provides ingredient suggestions, insertion buttons and validation in a larger panel. Choose **Use calculation**, then **Save changes** in the table. **Supported calculations** lists the accepted syntax. Examples explain the arithmetic; select relationships and values for your own protocol.

The **Preparation** column offers **Single ingredient**, **Pre-mix: keep proportions fixed**, and **Blend: vary each ingredient**. A pre-mix keeps the same ingredient percentages while the amount used can change. For a blend, set Lowest and Highest for each ingredient; the app chooses each amount separately. Both the proportions and the combined amount can change between formulations.

Ingredient limits can restrict combined amounts or finished-product properties. An empty minimum or maximum imposes no restriction on that side. Missing property values are unknown, rather than zero; complete the values before generating formulations with a limit on that property.

## Optional records

In **Preparation and records**, choose the records you need:

- **Vendor and SKU:** Enter values for each ingredient in the Ingredients table.
- **Lot:** Enter a lot number for each ingredient in **Make a round → Ingredient lot numbers** or in the workbook.
- **Custom fields:** Choose **Add your own recording field**, name the field, and choose each formulation or each ingredient in the round. Enter values in the app or workbook.

These records do not affect scores, and hiding a field preserves its values. The separate **Record changes from the planned amounts or settings** option adds workbook cells for what you actually used in each formulation. Imported corrections are used when the app learns from the results.

## Process studies

For a fermentation study, use numeric process settings such as temperature and time. A project containing only process settings does not need a batch size. Use separate measurements for time points, such as pH at 6 h and pH at 24 h. Named categories such as strain are not varied by this version.

## Saved projects and help

Projects are saved locally. Use **Save a copy of this project** before major changes. **Saved copies** shows recent copies and keeps older ones available separately.

Email sohum.patnaik@fsi.org, describing what happened and what you expected.

## Use from Python

Food Optimizer is also available as a Python package, for scripts and notebooks: [python-package/README.md](python-package/README.md).

## Run from source

```sh
pip install -r requirements.txt
streamlit run app.py
```
