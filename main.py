from pathlib import Path
from typing import Annotated
import pandas as pd
import pybedtools
import seaborn as sns 
import matplotlib.pyplot as plt 
import scipy.stats as ss
import numpy as np
def AnnotateIntronLength(intronPath):
    df = pd.read_table(intronPath, names=['chr','start','stop','name','score','strand'])
    df['score'] = df['stop']-df['start']
    return df

def countNintrons(intronPath):
    # Read the file
    df = pd.read_table(intronPath, names=['chr', 'start', 'stop', 'name', 'score', 'strand'])
    # Group by 'name' and aggregate required information
    grouped = df.groupby('name').agg(
        chr=('chr', 'first'),           # Assuming each gene has a unique chromosome
        start=('start', 'min'),         # Minimum start position per gene
        stop=('stop', 'max'),           # Maximum stop position per gene
        nIntrons=('name', 'size'),      # Count occurrences of each gene
        strand=('strand', 'first')      # Assuming consistent strand per gene
    ).reset_index()
    # Rename columns for clarity
    grouped.columns = ['name', 'chr', 'start', 'stop', 'score', 'strand']
    return grouped[['chr', 'start', 'stop', 'name', 'score', 'strand']]

def CalculateTotalIntronLength(intronPath):
    # Read the file
    df = pd.read_table(intronPath, names=['chr', 'start', 'stop', 'name', 'score', 'strand'])
    df['intron_length'] = df['stop']-df['start']
    # Group by 'name' and aggregate required information
    grouped = df.groupby('name').agg(
        chr=('chr', 'first'),           # Assuming each gene has a unique chromosome
        start=('start', 'min'),         # Minimum start position per gene
        stop=('stop', 'max'),           # Maximum stop position per gene
        intronLength=('intron_length', 'sum'),  # total intron length of each gene
        strand=('strand', 'first')      # Assuming consistent strand per gene
    ).reset_index()
    # Rename columns for clarity
    grouped.columns = ['name', 'chr', 'start', 'stop', 'score', 'strand']
    return grouped[['chr', 'start', 'stop', 'name', 'score', 'strand']]


def AssignScoreToIntervals(bed1, scoreDF):
    bed = pybedtools.BedTool(bed1)
    scoreBED = pybedtools.BedTool.from_dataframe(scoreDF)
    overlap = bed.intersect(scoreBED.fn,wb=True)
    overlap = overlap.to_dataframe(names= ['chr_1','start_1','stop_1','name_1','score_1','strand_1','chr', 'start', 'stop', 'name', 'score', 'strand'])
    #overlap = overlap[overlap['name_1']==overlap['name']]
    print(overlap)
    return overlap


def graphResult(dataDict, graphType, outfile, log=False, xtitle=None, ytitle=None, pltTitle=''):
    fig, ax = plt.subplots(figsize=(6, 6))
    if graphType=='cdf':
        sns.ecdfplot(data=dataDict)
        plt.xlabel(xtitle,fontsize=18)
        plt.ylabel('Proportion', fontsize=18)
        if log: ax.set(xscale="log")
    elif graphType=='boxplot':
        sns.boxplot(data=dataDict)
        plt.ylabel(ytitle,fontsize=18)
        if log: ax.set(yscale="log")
    elif graphType=='histogram':
        handles = []
        for key, value in dataDict.items():
            hist=sns.histplot(value,legend=key, alpha=0.5,stat='density',log_scale=True)
        plt.xlabel(xtitle,fontsize=18)
        plt.legend(labels=dataDict.keys())
        #if log: ax.set(xscale='log')
    elif graphType =='scatter':
        sns.scatterplot(data=dataDict,x='score', y='score_1')
        plt.ylabel(ytitle,fontsize=18)
        plt.xlabel(xtitle,fontsize=18)
        if log:
            ax.set(xscale='log')
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.title(pltTitle,fontsize=18)
    plt.tight_layout()
    plt.savefig(outfile)
    

def graphResult_combo(dataDict, graphType, outfile, log=False, xtitle=None, ytitle=None, pltTitle=''):
    fig, ax = plt.subplots(figsize=(6, 6))
    sns.ecdfplot(data=dataDict.values())[0]
    plt.xlabel(xtitle,fontsize=18)
    plt.ylabel('Proportion', fontsize=18)
    if log: ax.set(xscale="log")
    
    # Create a secondary y-axis to plot the histogram
    ax2 = ax.twinx()
    sns.kdeplot(data=dataDict.values()[1], color='orange', alpha=0.6, ax=ax2, label='Distribution of reads')
    ax2.set_ylabel('Frequency', color='orange')
    ax2.tick_params(axis='y', labelcolor='orange')
    
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.title(pltTitle,fontsize=18)
    plt.tight_layout()
    plt.savefig(outfile)




def getStats(dist1,dist2):
    # Find all unique numbers in both lists
    unique_numbers = np.unique(dist1 + dist2)
    # Initialize an empty array to store the frequencies
    frequency_matrix = np.zeros((2, len(unique_numbers)), dtype=int)
    # Count occurrences of each unique number in list1 and list2
    for i, num in enumerate(unique_numbers):
        print(num)
        frequency_matrix[0, i] = dist1.count(num)  # Frequencies for list1
        frequency_matrix[1, i] = dist2.count(num)  # Frequencies for list2
    print(ss.chi2_contingency(frequency_matrix))

def classifyIntrons(df):
    # Step 1: Sort introns within each gene based on strand
    # For the plus strand, sort by start position ascending
    # For the minus strand, sort by stop position descending
    df['sort_order'] = df.apply(lambda row: row['start'] if row['strand'] == '+' else -row['stop'], axis=1)
    df = df.sort_values(by=['name', 'sort_order']).reset_index(drop=True)

    # Step 2: Assign intron number and total introns for each gene
    df['intron_number'] = df.groupby('name').cumcount() + 1
    df['total_introns'] = df.groupby('name')['intron_number'].transform('max')
    df['intron_position'] = df.apply(label_intron_position, axis=1)
    return df[['chr','start','stop','name','intron_position','strand']]

def get_global_intron_counts(df):
    counts = {"first": 0, "second": 0, "internal": 0, "penultimate": 0, "ultimate": 0}
    
    for _, group in df.groupby("name"):
        n = len(group)
        if n == 1:
            continue
        elif n == 2:
            counts["first"] += 1
            counts["ultimate"] += 1
        elif n in (3, 4):
            counts["first"] += 1
            counts["internal"] += n - 1
            counts["ultimate"] += 1
        else:  # n >= 5
            counts["first"] += 1
            counts["second"] += 1
            counts["internal"] += n - 4
            counts["penultimate"] += 1
            counts["ultimate"] += 1
    return pd.DataFrame.from_dict(counts,orient='index',columns=['globalCount'])



def label_intron_position(row):
    #Define intron position labels based on the sorted order
    if row['intron_number'] == 1:
        return 'first'
    elif row['intron_number'] == row['total_introns']:
        return 'ultimate'
    elif row['intron_number'] == 2:
        return 'second'
    elif row['intron_number'] == row['total_introns'] - 1:
        return 'penultimate'
    else:
        return 'internal'

def getSpliceSite(df,fiveSS=False,threeSS=False):
    df['intervalStart'] = df['start']
    df['intervalStop'] = df['stop']
    if fiveSS:
        df.loc[df['strand']=='+', 'intervalStop'] = df['start']+1
        df.loc[df['strand']=='-', 'intervalStart'] = df['stop']-1
    if threeSS:
        df.loc[df['strand']=='+', 'intervalStart'] = df['stop']-1
        df.loc[df['strand']=='-', 'intervalStop'] = df['start']+1
    return df
        

def getDistances(dataFile, bedDistancesDF, upstreamOrDownStream):
    bedDistances= pybedtools.BedTool.from_dataframe(bedDistancesDF)
    bedDistances = bedDistances.sort()
    r = pybedtools.BedTool(dataFile)
    r=r.sort()
    print(dataFile)
    if upstreamOrDownStream=='upstream':
        closestData = r.closest(bedDistances,D='a',id=True,s=True)
    elif upstreamOrDownStream=='downstream':
        closestData = r.closest(bedDistances,D='a',iu=True,s=True)
    else:
        closestData=r.closest(bedDistances,d=True)
        
    closestData =closestData.to_dataframe(names=['chr_1','start_1','stop_1','name_1','score_1','strand_1','chr','start','stop','name','score','strand','distance'])
    
    if upstreamOrDownStream == 'upstream' or upstreamOrDownStream=='downstream': closestData = closestData[closestData['name_1']==closestData['name']]
    #closestData = closestData[closestData['name_1']==closestData['name']]
    return closestData


def rowLengths(bed):
    df=pd.read_csv(bed,sep='\t',names=['chr','start','stop','name','score','strand'])
    df['length']= df['stop']-df['start']
    return df['length'].to_list()




import typer
app = typer.Typer()

@app.command()
def segmentLengths(
    beds: Annotated[list[Path], typer.Option("--beds", "-b")],
    names: Annotated[list[str],typer.Option("--names","-n")],
    outfile: Annotated[Path, typer.Option("--outfile", "-o")],
    xtitle: Annotated[str,typer.Option('-x','--xtitle')],
    verbose: Annotated[bool,typer.Option('-v','--verbose')]=False
) -> None:
    outDict=dict()
    for bed, name in zip(beds,names):
        outDict[name]=rowLengths(bed)
    graphResult(outDict, 'cdf', outfile, xtitle=xtitle,log=True)
    if verbose:
        rows=[]
        for name, lengths in outDict.items():
            for l in lengths:
                rows.append({"name": name, "length": l})
        df = pd.DataFrame(rows)
        df.to_csv(Path(str(outfile.with_suffix("")) + ".verbose.txt"),sep='\t', index=False)

        




@app.command()
def nIntrons(
    beds: Annotated[list[Path], typer.Option("--beds", "-b")],
    names: Annotated[list[str],typer.Option("--names","-n")],
    intronBED: Annotated[Path, typer.Option("--intronBED", "-i")],
    outfile: Annotated[Path, typer.Option("--outfile", "-o")],
) -> None:
    outDict=dict()
    nIntronDF= countNintrons(intronBED)
    for bed, name in zip(beds,names):
        overlap= AssignScoreToIntervals(bed,nIntronDF)
        outDict[name]=overlap['score']
    values = list(outDict.values())
    getStats(values[0].to_list(),values[1].to_list())
    graphResult(outDict, 'boxplot', outfile, xtitle='nIntrons')


@app.command()
def totalIntronLength(
    beds: Annotated[list[Path], typer.Option("--beds", "-b")],
    names: Annotated[list[str],typer.Option("--names","-n")],
    intronBED: Annotated[Path, typer.Option("--intronBED", "-i")],
    outfile: Annotated[Path, typer.Option("--outfile", "-o")],
) -> None:
    outDict=dict()
    nIntronDF= CalculateTotalIntronLength(intronBED)
    for bed, name in zip(beds,names):
        overlap= AssignScoreToIntervals(bed,nIntronDF)
        outDict[name]=overlap['score']
    graphResult(outDict, 'cdf', outfile, xtitle='Total Intron Length',log=True)

@app.command()
def intronLength(
    bed: Annotated[str, typer.Option("--beds", "-b")],
    intronBED: Annotated[Path, typer.Option("--intronBED", "-i")],
    name: Annotated[str,typer.Option("--name","-n")],
    outfile: Annotated[Path, typer.Option("--outfile", "-o")],
)-> None:
    intronLengths = AnnotateIntronLength(intronBED)
    bedIntrons = AssignScoreToIntervals(bed, intronLengths)
    other = intronLengths[~intronLengths.isin(bedIntrons[['chr','start','stop','name','score','strand']].to_dict(orient='list')).all(axis=1)]
    
    b = pd.read_table(bed, names= ['chr','start','stop','name','score','strand'])
    other =intronLengths[~intronLengths.isin(b.to_dict(orient='list')).all(axis=1)]
    
    graphResult({name: bedIntrons['score'], 'other': other['score']}, 'boxplot', outfile, log=True,ytitle='log10(Intron Length)')

@app.command()
def score(
    beds: Annotated[list[Path], typer.Option("--beds", "-b")],
    names: Annotated[list[str],typer.Option("--names","-n")],
    scoreBED: Annotated[Path, typer.Option("--scoreBED", "-i")],
    title: Annotated[str,typer.Option("--title","-t")],
    outfile: Annotated[Path, typer.Option("--outfile", "-o")],
    xtitle: Annotated[str,typer.Option("--xtitle",'-x')]=None,
    log: Annotated[bool, typer.Option("--log","-l")]=False,
    verbose: Annotated[bool,typer.Option("--verbose","-v")]=False
)-> None:
    scoreDF = pd.read_table(scoreBED, names = ['chr','start','stop','name','score','strand'])
    outDict={}
    for bed,name in zip(beds,names):
        overlap= AssignScoreToIntervals(bed,scoreDF)
        outDict[name]=overlap['score']
    graphResult(outDict, 'cdf', outfile, log=log, pltTitle=title, xtitle=xtitle)
    if verbose:
        rows=[]
        for name, lengths in outDict.items():
            for l in lengths:
                rows.append({"name": name, "length": l})
        df = pd.DataFrame(rows)
        df.to_csv(Path(str(outfile.with_suffix("")) + ".verbose.txt"),sep='\t')

@app.command()
def intronPosition(
    bed: Annotated[str, typer.Option("--beds", "-b")],
    intronBED: Annotated[Path, typer.Option("--intronBED", "-i")],
    outfile: Annotated[Path, typer.Option("--outfile", "-o")],
    verbose: Annotated[bool,typer.Option("--verbose","-v")]=False,
    lengthNormalize: Annotated[bool,typer.Option("--lengthNorm","-l")]=False
)-> None:
    
    intronDF = pd.read_table(intronBED, names = ['chr','start','stop','name','score','strand'])
    intronDF = classifyIntrons(intronDF)
    bedAssignment = AssignScoreToIntervals(bed, intronDF)
    
    counts = bedAssignment['score'].value_counts()
    counts = counts.to_frame()

    globalCounts=get_global_intron_counts(intronDF)
    counts= pd.merge(counts,globalCounts,how='outer', left_index=True, right_index=True)
    counts['Fraction'] = counts['count']/counts['globalCount']
    if verbose: counts.to_csv(Path(str(outfile.with_suffix("")) + ".verbose.txt"),sep='\t')
    
    fig, ax = plt.subplots(figsize=(6, 6))
    sns.barplot(data=counts,y='Fraction',x=counts.index,
                order= ['first','second','internal','penultimate','ultimate'])
    plt.title('Distribution of records across intron locations')
    plt.ylabel('Number of records')
    plt.xlabel('')
    plt.tight_layout()
    plt.savefig(outfile)


@app.command()
def distance(
    beds: Annotated[list[Path], typer.Option("--beds", "-b")],
    names: Annotated[list[str],typer.Option("--names","-n")],
    intronBED: Annotated[Path, typer.Option("--intronBED", "-i")],
    outfile: Annotated[str, typer.Option("--outfile", "-o")],
    xtitle: Annotated[str,typer.Option('-x','--xtitle')],
    FiveSS: Annotated[bool, typer.Option("--5spliceSite","-5")]=False,
    ThreeSS: Annotated[bool,typer.Option("--3spliceSite","-3")]=False,
    stat: Annotated[str,typer.Option('--stat', '-s')]='none',
    verbose: Annotated[bool,typer.Option('--verbose','-v')]=False
)-> None:
    introns = pd.read_table(intronBED, names=['chr','start','stop','name','score','strand'])
    outDict = dict()
    if FiveSS:
        introns = getSpliceSite(introns, fiveSS=True)
        orientation = 'upstream'
    elif ThreeSS: 
        introns = getSpliceSite(introns, threeSS=True)
        orientation = 'downstream'
    else:
        introns['intervalStart'] = introns['start']
        introns['intervalStop'] = introns['stop']
        orientation = 'none'
    
    for bed, name in zip(beds,names):
        distances = getDistances(bed,introns[['chr','intervalStart','intervalStop','name','score','strand']],orientation)
        distances['distance'] = distances['distance'].abs()
        distances['distance']=distances['distance'] + 1
        outDict[name]=distances['distance'] 
    print('making graph')
    graphResult(outDict, 'cdf', outfile, xtitle=xtitle,log=True)
    if stat == 'FE':
        conditions= list(outDict.keys())
        a = (outDict[conditions[0]]==1).sum()
        b = outDict[conditions[0]].size - a
        c = (outDict[conditions[1]]==1).sum()
        d = outDict[conditions[1]].size -c
        print((a,b,c,d))
        print(ss.fisher_exact([[a,b],[c,d]]))
    if verbose:
        rows=[]
        for name, lengths in outDict.items():
            for l in lengths:
                rows.append({"name": name, "Distance": l})
        df = pd.DataFrame(rows)
        print(outfile)
        df.to_csv(Path(str(Path(outfile).with_suffix("")) + ".verbose.txt"),sep='\t')
        
if __name__ == "__main__":
    app()
