# Description
This repository contains notebooks that detail the data analysis and figure generation for the manuscript
"A large-scale optogenetic neurophysiology platform for improving accessibility in NHP behavioral experiments." 
Contained is a sample dataset that will allow the code to run on a smaller subset of the complete dataset. 

# System Requirements 
Python 9.3.6

Python packages and versions:
	pip 23.3.1,
	numpy 1.26.4,
	pandas 2.1.4,
	statsmodels 0.14.0,
	scipy 1.11.4,
	neo 0.13.1,
	mne 1.7.1,
	spectral-connectivity 1.1.2,
	scikit-learn 1.4.2,
	matplotlib 3.7.5,
	seaborn 0.12.2.
	
# Installation guide
If python is not downloaded, download the version specified along with the specified version of pip for package installation.
Use pip to install package dependencies. 

Estimated install time for Python: 20 minutes. 

Estimated time for repo download and package installation: 5 minutes.

# Instructions for use
Support files with shared functions across files are stored in three .py files. Each of these tool files is loaded into each notebook.
	data_tools,
	artifact_tools,
	plotting_tools.

Open each notebook file in Jupyter Notebook. Each notebook contains annotated code of the analysis pipeline. There is a description at the top of the notebook explaining the purpose, data used, method for analysis, and use case in the manuscript. 
The general framework for each file uses the following format:
	Description,
	Import packages and tool files,
	Load sample data,
	Preprocess data,
	Run analysis,
	Output plots.
Files that contain statistical comparisons print the p values for the conditions being compared in the output as text.

Estimated run time: 10 minutes.

# Demo
Each notebook plots figures used in the manuscript. 