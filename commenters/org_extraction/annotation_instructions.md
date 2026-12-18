

# Org Extraction Training Annotation Guide

## Overview
The objective of this annotation task is to train an algorithm to identify organization authors by extracting the appropriate parts of the source string and manually copy them to the "org_strings" field. The automatic algorithm is trained to replicated this output.

There are three basic steps to annotating each row:

1. Identify which valid org strings are present
2. Group org strings by org
3. Add manually entered strings where necessary

## 1. Identifying Valid Org Strings

### Who to include

**Include:**
- All organizations that jointly authored or signed the comment
- Both parent companies and subsidiaries (as separate organizations)
- Law firms and legal advocacy organizations who help write the letter (place them last)

**Exclude most employers and membership affiliations**
In general, exclude employers and membership affiliation such as clubs, schools, universities, hospitals (many commenters list their employer or some other affiliated organization even when they do not represent the organization).

However, there are important **exceptions to this rule:**
 - Individuals in **leadership positions** such as CEOs, directors, deans, and attorneys general can reasonably be inferred to be speaking on behalf of the organization, and their affiliated organizations should be included unless they explicitly declare that they are not representing their organization's views in the comment.
 - We also make an exception for **politicians** - for the purposes of identifying organizations, these individuals can be treated as if they represent the branch of government of which they are a member (even if the reality is a bit more complicated), and include branches of government as organizations.
 - Finally, comments submitted in **mass comment campaigns** mention that the writers are members of an organization without explicitly stating that the organization led the campaign. When in doubt, assume that the organization was involved and list it as an author.

**Exclude recipients and CC'd orgs**
Be careful not to include organizations that are intended to be recipients rather than senders. These are sometimes indicated by "CC:" or equivalent pattern. Refer to the original comment if unsure.


### What parts to include:

**Include** ***all*** **high-quality names for each organization**
A name is "high quality" if it:
  - Unambiguously identifies one of the main authoring organizations (when in doubt, Google it)
  - Appears in a "standard" context that we want the algorithm to learn is a good place to find the name. Examples include the "ORGANIZATION" field, the sender's signature block, or after the words "on behalf of" in the body text.
  - Exists as a single continuous piece of the source text (i.e., is not broken by additional words or punctuation in the middle)

**Include local branch, location, and department descriptors**
Include Local branch, location, and department descriptors when they appear as a part of the name.

**Include names which have been corrupted by typos or OCR errors.**
Include names that have been corrupted by typos or OCR errors as long as they are still mostly legible, even out of context.

**Include compound names**
Occasionally, authors list multiple related organizations in a way that is impossible to separate. For example, "*Attached is the Nature Conservancy in Minnesota, North Dakota, South Dakota and Iowa comments...*"

In these cases, treat the compound name as if it is a parent company, with the component names as subsidiaries. Include the original compound name as if it is a distinct organization


**Exclude most acronyms and short-form names**
Most acronyms and short-form names should be ignored. However, an acronym or short-form name can be included if:

  1. It is the only version of the name present in the source text, or
  3. It unambiguously identifies the main authoring organization or parent organization (e.g. "Sierra Club",' "BP", "Boeing", "AFL-CIO"')



**Try to follow consistent contextual hints**
The automatic extraction algorithm must learn to use contextual hints to identify the locations in a piece of text where authoring org's names appear. Essentially, the algorithm is learning rules such as:

- *"The phrase 'on behalf of' always indicates that an authoring organization name comes next"*
- *"The ORGANIZATION field always contains an authoring organization"*
- *"If the first body paragraph starts with an organization name, that organization is one of the authors"*

In reality, none of these patterns will hold 100% of the time, and with enough training data the algorithm will (hopefully) learn more complex rules that include exceptions and special cases. However, the algorithm will learn more quickly and be more "confident" when the training data follows consistent patterns that can be represented with a small number of simple rules.

When in doubt about which names should be included, or which parts of the name, use the option that is most consistent with the rest of the training data in terms of where the names appear in the comment and how they are represented. One way to work through a specific case is to imagine replacing the name with a generic name like "Organization X". Which words would need to be replaced in order for the comment to make the most sense? These are the words that should be copied to the org_strings field.

### Formatting
- Each name must appear on a *single line* (replace any line-breaks that appear inside a name with a single space)
- Where possible, each name should *exactly match* a single piece of the source text (note that the extraction algorithm must be able to find these names *exactly* source text to learn which parts should be extracted)


## 2. Grouping Org Strings

**Group names that represent the same organization together**

- Names that represent the *same organization* should be separated by a *single line break*
- Names representing *different organizations* should be separated by an *empty line* (two line breaks)
  - Corporate subsidiaries should be considered separate organizations from their parent companies
  - Local branches can also be considered separate organizations if multiple branches are listed
- Order names by importance.
  - If there is a "main" authoring organization with additional co-signatories, place the main organization first.
  - Place law firms and lobbying firms that are representing a client last


## 3. Manual Entries

**Add manually entered organization names when appropriate**

- If an org name contains spelling mistakes or OCR errors, add a manually corrected string into the same name group (unless it is already present because the name appears in another place without error).

- Manually add names that cannot be found in the "source_string" text. When possible, copy and past these names from the comment text.
