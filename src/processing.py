## Module for processing simulation results and generating tables for reporting ##

## Importing needed packages ## 
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from functions import black_scholes_price
from experiments import experiments_setting, deduplicate_results

def basic_summary_for_all_estimators(fixed_seed=None, fixed_R=1000):
    """ 
    Summarize the results for all estimators.
    """

    cols = ['estimate', 'est_variance', 'SE', 'lower_ci', 'upper_ci', 'runtime']
    estimators = {
        'Crude Monte Carlo': 'crude_mc.csv',
        'Antithetic Variates': 'antithetic_mc.csv',
        'Control Variates': 'control_mc.csv',
        'Stratified Sampling': 'stratified_mc.csv',
        'Stratified Sampling Optimal': 'stratified_optimal_mc.csv'
    }
    rows_names = estimators.keys()

    results = pd.DataFrame(columns=cols, index=rows_names)
    errors = pd.DataFrame(columns=['error'], index=rows_names)

    for estimator_name, estimator_file in estimators.items():

        df = pd.read_csv(f"results/{estimator_file}")

        # Filter results for the current estimator
        estimator_results = df

        # Apply fixed seed and R if provided
        if fixed_seed is not None:
            estimator_results = estimator_results[estimator_results['seed'] == fixed_seed]
        if fixed_R is not None:
            estimator_results = estimator_results[estimator_results['R'] == fixed_R]

        estimator_results = deduplicate_results(estimator_results)
        estimator_results = estimator_results[(estimator_results['C'] == np.inf) & (estimator_results['n'] == 1)]

        # Compute summary statistics
        mean_estimate = estimator_results['estimate'].mean()
        mean_variance = estimator_results['est_variance'].mean()
        mean_SE = estimator_results['SE'].mean()
        mean_lower_ci = estimator_results['lower_ci'].mean()
        mean_upper_ci = estimator_results['upper_ci'].mean()
        mean_runtime = estimator_results['runtime'].mean()
        results.loc[estimator_name] = [mean_estimate, mean_variance, mean_SE, mean_lower_ci, mean_upper_ci, mean_runtime]

        error = np.abs(mean_estimate - black_scholes_price(100, 100, 0.05, 0.125, 1))
        errors.loc[estimator_name] = error
        
    return results, errors



def generate_decent_latex_table(df, filename, caption, label):
    """
    Generate a LaTeX table from a DataFrame with desired formatting.
    """
    df_tex = df.copy()
    
    df_tex = df.reset_index().copy()
    df_tex = df_tex.rename(columns={df_tex.columns[0]: "Metoda estymacji"})
    
    # Słownik tłumaczeń i łamania linii (klucze muszą pasować do nazw kolumn w df)
    col_names = {
        'estimate': r'\begin{tabular}[t]{@{}r@{}}Estymowana \\ wartość\end{tabular}',
        'est_variance': r'\begin{tabular}[t]{@{}r@{}}Estymowana \\ wariancja\end{tabular}',
        'SE': 'SE',
        'lower_ci': r'\begin{tabular}[t]{@{}r@{}}Dolna \\ granica 95\% CI\end{tabular}',
        'upper_ci': r'\begin{tabular}[t]{@{}r@{}}Górna \\ granica 95\% CI\end{tabular}',
        'runtime': r'\begin{tabular}[t]{@{}r@{}}Czas \\ wykonania\end{tabular}',
        'error': r'\begin{tabular}[t]{@{}r@{}}Błąd \\ estymacji\end{tabular}'
    }

    # Handling column names 

    new_cols = {}
    for col in df_tex.columns:
        if col in col_names:
            new_cols[col] = col_names[col]
        else:
            new_cols[col] = str(col).replace('_', r'\_')
            
    df_tex = df_tex.rename(columns=new_cols)
    
    col_format = "l" + "r" * (len(df_tex.columns))
    
    tabular_code = df_tex.to_latex(
        index=False,
        escape=False,
        float_format="%.2f",
        column_format=col_format
    )
    
    code = rf"""\begin{{table}}[htbp]
    \centering
    \caption{{{caption}}}
    \label{{{label}}}
    \adjustbox{{max width=\textwidth}}{{%
    {tabular_code.strip()}%
    }}
    \end{{table}}
    """

    with open(filename, 'w', encoding='utf-8') as f:
        f.write(code)  

    print(f"LaTeX table saved to {filename}") 


if __name__ == "__main__":
    # Setup of data
    experiments_setting()
    
    # Load results from CSV files
    result_files = [
        'crude_mc.csv',
        'antithetic_mc.csv',
        'control_mc.csv',
        'stratified_mc.csv',
        'stratified_optimal_mc.csv'
    ]

    # Generate summary for all estimators
    summary, errors = basic_summary_for_all_estimators(fixed_seed=None, fixed_R=1000)

    # Save summary to CSV and LaTeX files
    summary.to_csv('results/summary_all_est_n1_R1000.csv', index=True, encoding='utf-8')
    errors.to_csv('results/errors_all_est_n1_R1000.csv', index=True, encoding='utf-8')

    # Latex code generation for summary and errors

    generate_decent_latex_table(summary, 'results/summary_all_est_n1_R1000.tex',
                                caption="Podsumowanie wyników dla wszystkich estymatorów przy n=1 i R=1000",
                                label="tab:summary_all_estimators")
    generate_decent_latex_table(errors, 'results/errors_all_est_n1_R1000.tex',
                                caption="Błędy estymacji dla wszystkich estymatorów przy n=1 i R=1000",
                                label="tab:errors_all_estimators")



