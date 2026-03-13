Data Handling

Data handling refers to the process of accessing, collecting, and loading data 
from different sources so it can be used for analysis or machine learning.

Common data sources include CSV files, JSON files, databases, and web data.


1. CSV Files

CSV (Comma Separated Values) files store data in tabular format where 
each row represents a record and columns are separated by commas.

Used when datasets are stored as structured tables in local files.

Function used:
pd.read_csv()


2. JSON Files

JSON (JavaScript Object Notation) is a structured data format commonly 
used in APIs and web applications.

Used when data is stored as key-value pairs or nested objects.

Function used:
pd.read_json()


3. SQL Databases

SQL databases store data in tables that can be accessed using SQL queries.

Used when datasets are stored in relational databases such as 
MySQL, PostgreSQL, or SQLite.

Function used:
pd.read_sql()


4. Web Scraping

Web scraping is the process of extracting data from websites 
by parsing HTML content.

Used when data is available on web pages but not provided as 
downloadable datasets.

Libraries used:
requests
BeautifulSoup


5. APIs

APIs (Application Programming Interfaces) allow programs to retrieve 
structured data from web services.

Used when data is provided by online platforms such as weather 
services, financial data providers, or social media platforms.

Library used:
requests