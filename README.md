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
Each notebook expected outputs are shown below:

## figure_artifact_rejections
![Alt text](demo_files/artifact_removal_1.png)
![Alt text](demo_files/artifact_removal_2.png)
![Alt text](demo_files/artifact_removal_3.png)
![Alt text](demo_files/artifact_removal_4.png)
![Alt text](demo_files/artifact_removal_5.png)
![Alt text](demo_files/artifact_removal_6.png)
![Alt text](demo_files/artifact_removal_7.png)
![Alt text](demo_files/artifact_removal_8.png)
![Alt text](demo_files/artifact_removal_9.png)
![Alt text](demo_files/artifact_removal_10.png)

## figure_power_red_tissue_blue
![Alt text](demo_files/red_tissue_blue_1.png)
![Alt text](demo_files/red_tissue_blue_2.png)
![Alt text](demo_files/red_tissue_blue_3.png)
![Alt text](demo_files/red_tissue_blue_4.png)
![Alt text](demo_files/red_tissue_blue_5.png)
![Alt text](demo_files/red_tissue_blue_6.png)
![Alt text](demo_files/red_tissue_blue_7.png)

## figure_power_change_vs_distance
![Alt text](demo_files/distance_1.png)
![Alt text](demo_files/distance_2.png)
![Alt text](demo_files/distance_3.png)
![Alt text](demo_files/distance_4.png)
![Alt text](demo_files/distance_5.png)
![Alt text](demo_files/distance_6.png)


## figure_evoked_response_map_behavior
![Alt text](demo_files/ev_map_1.png)
![Alt text](demo_files/ev_map_2.png)
![Alt text](demo_files/ev_map_3.png)
![Alt text](demo_files/ev_map_4.png)
![Alt text](demo_files/ev_map_5.png)
![Alt text](demo_files/ev_map_6.png)

# Figure no opsin expression controls
![Alt text](demo_files/ev_no_opsin.png)
![Alt text](demo_files/ev_low_opsin.png)

## figure_behavior_reaction_time_path_length
![Alt text](demo_files/reach_path_1.png)
![Alt text](demo_files/reach_path_2.png)
![Alt text](demo_files/reach_path_3.png)
![Alt text](demo_files/reach_path_4.png)
