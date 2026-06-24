## **India Air Quality & Crop Yield — EDA Lab Data Preprocessing, Visualisation & Exploration Combined Lab Sheet** 

June is globally recognised as Environment Awareness Month, with World Environment Day celebrated on June 5 to encourage action to protect our planet and promote sustainable living. 

In connection with this global initiative, this lab exercise focuses on exploring environmental and agricultural data through the lens of Machine Learning and Data Analytics. 

## **Aim** 

To investigate whether worsening air quality across Indian states is linked to declining agricultural output by independently choosing, applying, and justifying appropriate data analysis and visualisation techniques on raw, messy, real-world datasets. 

## **Objectives** 

- Independently assess data quality and decide on appropriate treatment strategies 

- Select and justify suitable visualisation techniques for a given analytical problem 

- Detect anomalies, patterns, and relationships in environmental data 

- Derive and communicate meaningful inferences to both technical and non-technical audiences 

- Develop critical thinking around data limitations and confounding factors 

- Dataset provided 

Two CSV files are provided: dataset 

city_aqi.csv contains city-level air quality readings (City, State, Date, AQI, PM2.5, PM10, NO2, CO) from 2015–2023. crop_yield.csv contains state-level crop production records (State, Year, Crop, Season, Area, Production) for the same period. 

The files are raw and unverified. They may contain missing values, inconsistent entries, duplicate records, and extreme anomalies. It is your responsibility as an analyst to discover and address all issues before drawing any conclusions. 

Each task below presents a real-world problem. You must decide what to do, how to do it, and why — then document your reasoning in a markdown cell alongside your code. There are no prescribed methods unless stated. 

**Data preprocessing and visualisation** 

## **Lab 1** 

10 marks 

## **Task 1** 

A junior analyst hands you two CSV files and says — "I have no idea what's in these. We need to use them to build a machine learning model next week." Before any analysis can begin, you need to understand what you are working with. 

Investigate both files thoroughly. Produce a structured summary that gives a complete first-impression picture of the data — its size, its contents, and where it might be problematic. Decide what information a data scientist would need before trusting this data, and make sure your summary covers all of it. 

A structured data profile for each file in a markdown cell 

At least one written observation about what concerns you after the inspection 

_Think: What does a data scientist need to know about a dataset before using it? What functions help you find that?_ 2 marks Completeness of profile + written concern 

## **Task 2 The data has holes — and not all holes are equal** 

After the inspection, it is clear that several columns have missing values. A colleague suggests simply deleting all rows with any null value. Another suggests filling everything with the mean. You are not sure either approach is right. 

Devise your own missing value treatment strategy. For each column with missing data, decide whether to drop it, drop affected rows, or impute — and explain why that choice is appropriate for that specific column. Apply your strategy and verify it worked. 

A markdown cell that justifies each decision column by column Before and after null counts as evidence the treatment worked 

_Think: Does the volume of missing data matter? Does the column type matter? What does imputing with mean vs median assume about the data? 2 marks_ 

## **Task 3 The two files disagree on how to spell "Tamil Nadu"** 

You need to combine both files later in the lab using the State column as the common key. But when you look closely, the same state appears with different spellings, extra spaces, or old names across the two files. There are also rows that appear more than once for no clear reason. 

Make both files agree on state names and remove any redundant records. Document every inconsistency you found and how you resolved it. Show that the files are now ready to be merged reliably. 

A list of all inconsistencies found and the fix applied for each Record counts before and after to prove duplicates were removed 

_Think: What could go wrong in a merge if state names don't match exactly? How would you systematically find all variants of a state name?_ 2 marks 

## **Task 4** 

## **Where do most cities actually sit on the AQI scale?** 

The pollution control board wants to know — are most Indian cities moderately polluted, or is the problem concentrated in just a few places? They also want to know whether the average AQI is a fair number to report publicly, or whether extreme cities are pulling it up unfairly. 

Investigate the shape of the AQI distribution. Decide which visualisation(s) best answer both questions the board is asking, justify your choice, produce the plot(s), and record two specific observations that directly address their concerns. 

Your chosen plot(s) with fully labelled axes and a descriptive title 

A markdown cell with your justification for the chosen plot type and two observations 

_Think: Which plot shows where values cluster? Which one reveals extreme values? Do you need one plot or two to answer both questions?_ 2 marks 

## **Task 5** 

## **Something is making the average AQI look worse than it is** 

A data quality report flags that a few AQI readings in the dataset are implausibly high — values that no monitoring station should realistically record. If left in, these values will distort every statistic and model built on this data. The team lead asks you to "handle the extreme values properly" but does not tell you how. 

Identify whether extreme values exist, quantify them, decide on an appropriate treatment method, apply it, and demonstrate that the data is now cleaner. Justify every decision you make. 

The method you chose to detect extremes and why The count of values affected and the treatment applied 

A visual comparison of the data before and after treatment 

_Think: Should extreme values always be deleted? What are the alternatives? How do you prove your treatment actually worked?_ 2 marks 

