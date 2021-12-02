

# Org Extraction Training Annotation Guide


## Overview

Many comments submitted to regulators are written on behalf of *organizations* rather than individuals. Identifying these organizations is an important step for answering many interesting research questions. Unfortunately, the agencies that receive comments are not very consistent about identifying the organizations associated with each comment, and a substantial amount of data cleaning is required to obtain good information about commenting organizations. The first step in this cleaning process is to train an NLP algorithm to extract the names of commenting organizations from strings of text found in the comment metadata and attachments. This requires manually annotating samples of the strings with the correct output for the algorithm to learn.

The strings are pulled from several locations where organization names are often mentioned, including:

- The comment metadata "title" field
- The comment metadata "organization" field
- The intro of the comment text
- The closing of the comment text

## Instructions

The manual training data consists of a CSV file with three columns:

  - "string": This is the raw source string extracted from the data (Do not edit).
  - "source": The location where the string was found (Do not edit).
  - "org_strings": *This is the field to edit.*

The task is to list all the names of commenting organizations within each string in the neighboring "org_strings" cell.

- The names should be copied names exactly from the source string without any edits. The NLP algorithm needs to be able to find each org string in the main string. Using copy-and-paste is the safest way to construct the org strings.

  - One important exception: It is occasionally necessary to remove line breaks and replace them with spaces. This is required if a name extends across multiple lines in the source string.

- Many strings will have no organizations. In this case, leave the org_strings field empty.

- When there are multiple organizations associated with a comment, each name should be separated by a line break (created with Ctrl+Enter or a similar hotkey in most spreadsheet editors). In the examples below, line breaks are indicated with a newline character ("\n"), but most spreadsheet editors will show the names on separate lines within a cell.


**Simple Examples:**

   | string | org_strings |
   | --- | --- |
   | Comment from Chris Graves | |
   | Comment Submitted by Sharon Mullon, Long Island Housing Partnership, Inc. | Long Island Housing Partnership, Inc. |
   | Lakeland Model Aircraft Clunb and Somerset Signal Sensers R/C Club | Lakeland Model Aircraft Clunb\nSomerset Signal Sensers R/C Club |

**Editing and Saving**

The training data is stored as a UTF8-encoded CSV file. This means that there can be special characters in the text, and the file needs to be loaded and saved in the appropriate format. Unfortunately, ***Microsoft Excel has issues with UTF8 encoding and will break the file***.

Use [Google Sheets](https://www.google.com/sheets/about/), [Open Office Calc](https://www.openoffice.org/download/index.html), or some other editor that can reliably handle UTF8 text.


## Guiding principles

The overarching goal is to identify the organizations that could reasonably be interpreted as *authoring* a comment with as much precision as possible.

The following questions can be used as a guide:

1. Does the string include an organization name? (individuals, even important ones like politicians, do not count)
2. Is does the comment represent communication from that organization (it's not just mentioned just an employer or affiliation)?
3. Is there way to extract the organization name from the string "in one piece" such that the name is still recognizable and distinct? (acronyms are allowed)

If the answer to all three questions above is "yes", then the organization name should be added to the "org_strings" cell. A certain amount of judgement (and sometimes guesswork) is required. If in doubt, google the organization name.


## Conventions

Follow these conventions to make it easier to train the algorithm and interpret it's output.

**Who to include:**

- Include all organizations that jointly authored the comment (separated by line breaks):

  | string | org_strings |
  | --- | --- |
  | Comment suggesting amended wording to sections of the proposed rule, submitted by Joel Ruselink, Project Geologist, August Mack Environmental, Inc. / Academy of Certified Hazardous Materials Managers (ACHMM) | August Mack Environmental, Inc.\nAcademy of Certified Hazardous Materials Managers (ACHMM) |
  | Comment submitted by Glen H. Spain, Northwest Regional Director, Pacific Coast Federation of Fishermen's Associations (PCFFA) and on behalf of Institute for Fisheries Resources (IFR) | Pacific Coast Federation of Fishermen's Associations (PCFFA)\nInstitute for Fisheries Resources (IFR) |


- Include both parent companies and subsidiaries:

  | string | org_strings |
  | --- | --- |
  |Attached please find the comments of United Technologies Aerospace Systems (UTAS), a division of United Technologies Corporation | United Technologies Aerospace Systems (UTAS)\nUnited Technologies Corporation |


- Include law firms and legal advocacy organizations who help write the letter:

  | string | org_strings |
  | --- | --- |
  | Comment from Certified Color Manufacturers Association (Bonner, Thompson, o'Connell & Gaynes) | Certified Color Manufacturers Association\nBonner, Thompson, o'Connell & Gaynes |
  | Comment submitted by Richard C. Young, M.S. Senior Scientist, Breedlove, Dennis, Young & Associates, Inc., on behalf of Wolf River Migitation Bank, L.L.C. | Breedlove, Dennis, Young & Associates, Inc.\nWolf River Migitation Bank, L.L.C. |
  | Comment submitted by Tosh Sagar, Associate Attorney, Earthjustice on behalf of Sierra Club et al. | Earthjustice\nSierra Club |


- *Do not* include employers and membership affiliations (including clubs, schools, universities, hospitals, and branches of government) unless it seems likely that the comment was written on behalf of the organization.
  - Use best judgement here. For example, CEOs, directors, deans, and attorneys general can reasonably be inferred to be speaking on behalf of the organization.

  | string | org_strings |
  | --- | --- |
  | Dear Dr. Lewis: I'm an employee of Cal-Maine Foods Inc. The Proposed Rule Making announced by USDA's Agricultural Marketing Service (AMS) (RIN 0581-AD44) | |
  | Andrew Baird, Director, Government Relations, Encompass Health | Encompass Health |
  | Joseph H. K. Pechmann, Associate Professor of Biology, Western Carolina University | |
  | Sincerely, Robert Shulman, MD Baylor College of Medicine, Texas Children's Hospital, Houston, TX | |
  | Comment submitted by William Stubblefield, Professor, Environmental and Molecular Toxicology, Oregon State University on behalf of Aluminum Ecotoxicity Research Group | Aluminum Ecotoxicity Research Group |
  | Honorable Ron Klink, House of Representatives - Comments |  |  
  | NRA Member | |
  | Attached is a letter from Arkansas Attorney General Dustin McDaniel. Please allow it to serve as his comment regarding the Prevention of Significant Deterioration and Title V Greenhouse Gas Tailoring Rule. Thank you for your attention to this matter. | Arkansas |


- Include organizations that appear to have spearheaded a mass mailing campaign:

  | string | org_strings |
  | --- | --- |
  | Planned Parenthood Mass Mailing, Nancy, Wall - AZ | Planned Parenthood |




**What parts to include:**


- Keep only the highest level of each organization (omit boards, departments, divisions, and bureaus, unless these appear to be the main organization):

  | string | org_strings |
  | --- | --- |
  | Comment submitted by William G. Truex, Chairman, Charlotte County Board of County Commissioners, Charlotte County Government | Charlotte County Government |
  | Comment submitted by R .T. Richards, General Manager, Environmental and Product Safety Department, Texaco Inc. [A-96-27-VIII-D-2] | Texaco Inc. |
  | Comment submitted by Mary Uhl, Chief, Air Quality Bureau, State of New Mexico Enviroment Department | State of New Mexico Enviroment Department |


- Include all versions of an organization's name (note: "dba" is short for "doing business as"):

  | string | org_strings |
  | --- | --- |
  | Bed Rock, Inc. dba Tri-State Motor Transit Co. | Bed Rock, Inc.\nTri-State Motor Transit Co. |
  | To Whom It May Concern: Southern Recycling-EMR (SoRec) is the highest volume marine ferrous producer in the United States.  SoRec utilizes U.S. Navy as well | Southern Recycling-EMR (SoRec)\nSoRec |


- Include short-form names that occur following the full name as part of the name:

  | string | org_strings |
  | --- | --- |
  | College of William and Mary (CWM) | College of William and Mary (CWM) |
  | Ministry of Agriculture Livestock and Food Supply - MAPA | Ministry of Agriculture Livestock and Food Supply - MAPA |
  | Comment submitted by Steven D. Meyers, Counsel, Environmental, Health & Safety (EHS)-Air Programs, General Electric Company (GE) | General Electric Company (GE) |


- Include names that appear only as stand-alone acronyms, as long as the acronym seems to identify a specific organization (if in doubt, google it):

  | string | org_strings |
  | --- | --- |
  | AFGE | AFGE |
  | EAA and AOPA | EAA\nAOPA |
  | Sincerely, Bill Sells, Vice President - Government Relations, SGMA | SGMA |


- Include local branch descriptors in the name:

  | string | org_strings |
  | --- | --- |
  | Sierra Club, Pennsylvania Comments | Sierra Club, Pennsylvania |
  | Brickworkers Union local 230 | Brickworkers Union local 230  |


- Include locations in the name if they seem vital to the name or could be important for disambiguation:

  | string | org_strings |
  | --- | --- |
  | Mountain Guides of Alaska | Mountain Guides of Alaska |


- Include legal endings, with punctuation:

  | string | org_strings |
  | --- | --- |
  | The Rentit Shop Inc. - Comments | The Rentit Shop Inc. |
  | Embraer - Empresa Brasileira de Aeronautica S.A. | Embraer - Empresa Brasileira de Aeronautica S.A. |4
  | American Honda Motor Co., Inc. | American Honda Motor Co., Inc. |


- Drop "the" from the name unless it appears to be an important part of the name. Capitalization is a useful hint (though it can be ambiguous at the start of a sentence):

  | string | org_strings |
  | --- | --- |
  | comment submitted by the College of William and Mary | College of William and Mary |
  | The After-School Corporation | The After-School Corporation |
  | Dear Ms. Giuliano:\nThe Association of Assistive Technology Act Programs (ATAP), a 501(c)(3) non-profit, is a national, member-based organization whose members include the programs funded under the Assistive Technology Act (AT Act). | Association of Assistive Technology Act Programs (ATAP) |
  | "Dear Mr. Gaina:\nOn behalf of The Institute of Student Loan Advisors (TISLA), thank you for the opportunity to provide comments on the most recent draft regulations concerning the eligibility criteria and related" | The Institute of Student Loan Advisors (TISLA) |


**The one case where editing the middle of a name is required:**

- Replace line breaks in the middle of names with a single space

  | string | org_strings |
  | --- | --- |
  | Please find attached the supplemental comments of the Cheyenne River Housing\nAuthority. | Cheyenne River Housing Authority |
