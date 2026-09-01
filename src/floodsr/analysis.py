"""Standalone analysis utilities for post-processing experiment logs and results.

These helpers parse training/inference log files, aggregate metrics across
runs, detect outliers, and produce comparison plots. They support the
parameter studies reported in the paper but are not part of the main
example1 workflow (see data_postprocessing.py for that).
"""

import numpy as np
import re
import glob
import os
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
import pickle
from itertools import zip_longest
from collections import defaultdict

def process_logs_outputs_into_files(folder_paths, save_path, number_of_runs_to_write_per_parameter=50):
    """Parse training log files and write metric summary tables."""
    os.makedirs(save_path, exist_ok=True)
    header_common = ['global_loss', 'global_mse', 'global_mae', 'global_masked_mse', 'global_masked_mae', 'global_vol_error', 'global_far', 'global_hit', 'global_csi', 'real_loss', 'real_mse', 'real_mae', 'real_masked_mse', 'real_masked_mae', 'real_vol_error', 'real_far', 'real_hit', 'real_csi']
    header_MAEMassWetDry = ['name', 'lambda', 'beta'] + header_common
    header_MAESoftcsi = ['name', 'alpha'] + header_common
    header_MSESoftcsi = ['name', 'alpha'] + header_common
    header_MAEWetSoftcsi = ['name', 'alpha'] + header_common
    header_MAEMSE = ['name', 'omega'] + header_common
    header_failed_run = ['name', 'FailReason']
    results_mae_mass_wetdry, results_mae_softcsi, results_mse_softcsi, results_mae_wet_softcsi, results_mae_mse, results_failed_run = ([], [], [], [], [], [])

    def natural_sort_key(s):
        """Return a natural sorting key for filenames."""
        return [int(text) if text.isdigit() else text.lower() for text in re.split('(\\d+)', os.path.basename(s))]
    files = []
    for folder in folder_paths:
        files.extend(sorted(glob.glob(os.path.join(folder, 'Models*.o')), key=natural_sort_key))
    best_by_conf = {}
    for fp in files:
        name = os.path.basename(fp).strip()
        m = re.match('(.+)-(\\d+)\\.o$', name)
        if m:
            conf, job = (m.group(1), int(m.group(2)))
            prev = best_by_conf.get(conf)
            if prev is None or job > prev[0]:
                best_by_conf[conf] = (job, fp)
        else:
            best_by_conf[name] = (-1, fp)
    files = sorted([v[1] for v in best_by_conf.values()], key=natural_sort_key)
    for file in files:
        file_name = os.path.basename(file)
        with open(file, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
        which_loss = re.search('WHICH_LOSS:\\s*(\\S+)', content)
        alpha_csi_mae = re.search('ALPHA_CSI:\\s*([0-9.eE+-]+)', content)
        beta = re.search('BETA_MASS:\\s*([0-9.eE+-]+)', content)
        lambd = re.search('LAMBDA_DRY:\\s*([0-9.eE+-]+)', content)
        alpha_csi_mse = re.search('ALPHA_CSI_MSE:\\s*([0-9.eE+-]+)', content)
        alpha_csi_wet_mae = re.search('ALPHA_CSI_WETMAE:\\s*([0-9.eE+-]+)', content)
        omega = re.search('OMEGA_MSE:\\s*([0-9.eE+-]+)', content)
        which_loss = which_loss.group(1) if which_loss else ''
        alpha_csi_mae = float(alpha_csi_mae.group(1)) if alpha_csi_mae else float('nan')
        beta = float(beta.group(1)) if beta else float('nan')
        lambd = float(lambd.group(1)) if lambd else float('nan')
        alpha_csi_mse = float(alpha_csi_mse.group(1)) if alpha_csi_mse else float('nan')
        alpha_csi_wet_mae = float(alpha_csi_wet_mae.group(1)) if alpha_csi_wet_mae else float('nan')
        omega = float(omega.group(1)) if omega else float('nan')

        def extract_metrics(block):
            """Extract selected metrics from a log text block."""

            def get(pattern):
                """Extract a numeric metric value from text."""
                m = re.search(pattern, block)
                return float(m.group(1)) if m else float('nan')
            return [get(p) for p in ['Loss:\\s*([0-9.eE+-]+)', 'MSE:\\s*([0-9.eE+-]+)', 'MAE:\\s*([0-9.eE+-]+)', 'Masked MSE:\\s*([0-9.eE+-]+)', 'Masked MAE:\\s*([0-9.eE+-]+)', 'Volume Rel Error.*\\(%\\):\\s*([0-9.eE+-]+)', 'FAR=([0-9.eE+-]+)%', 'HIT=([0-9.eE+-]+)%', 'CSI=([0-9.eE+-]+)%']]
        global_block = re.search('=== Global Test Results ===(.*?)={5,}', content, re.DOTALL)
        real_block = re.search('=== Real Case Results ===(.*?)={5,}', content, re.DOTALL)
        global_metrics = extract_metrics(global_block.group(1)) if global_block else [float('nan')] * 9
        real_metrics = extract_metrics(real_block.group(1)) if real_block else [float('nan')] * 9
        if which_loss == 'MAEMassConservationAndWetDryLoss':
            results_mae_mass_wetdry.append([file_name, lambd, beta] + global_metrics + real_metrics)
        elif which_loss == 'MAESoftCSILoss':
            results_mae_softcsi.append([file_name, alpha_csi_mae] + global_metrics + real_metrics)
        elif which_loss == 'MSESoftCSILoss':
            results_mse_softcsi.append([file_name, alpha_csi_mse] + global_metrics + real_metrics)
        elif which_loss == 'WetMAEWithSoftCSILoss':
            results_mae_wet_softcsi.append([file_name, alpha_csi_wet_mae] + global_metrics + real_metrics)
        elif which_loss == 'MAEMSELoss':
            results_mae_mse.append([file_name, omega] + global_metrics + real_metrics)
        else:
            results_failed_run.append([file_name, 'WHICH_LOSS missing or invalid'])
    output_configs = [(results_mae_mass_wetdry, os.path.join(save_path, 'MAEMassConservationAndWetDryLoss.txt'), os.path.join(save_path, 'MAEMassConservationAndWetDryLoss_Averages.txt'), header_MAEMassWetDry), (results_mae_softcsi, os.path.join(save_path, 'MAESoftCSILoss.txt'), os.path.join(save_path, 'MAESoftCSILoss_Averages.txt'), header_MAESoftcsi), (results_mse_softcsi, os.path.join(save_path, 'MSESoftCSILoss.txt'), os.path.join(save_path, 'MSESoftCSILoss_Averages.txt'), header_MSESoftcsi), (results_mae_wet_softcsi, os.path.join(save_path, 'WetMAEWithSoftCSILoss.txt'), os.path.join(save_path, 'WetMAEWithSoftCSILoss_Averages.txt'), header_MAEWetSoftcsi), (results_mae_mse, os.path.join(save_path, 'MAEMSELoss.txt'), os.path.join(save_path, 'MAEMSELoss_Averages.txt'), header_MAEMSE)]

    def format_row(row, header, length_flag=35):
        """Format a row for fixed-width text output."""
        row_filled = list(zip_longest(row, header, fillvalue='NaN'))
        return ''.join((str('NaN' if isinstance(x[0], float) and np.isnan(x[0]) else x[0]).ljust(length_flag)[:length_flag] for x in row_filled))

    def format_header(header, length_flag=35):
        """Format a header for fixed-width text output."""
        return ''.join((str(h).ljust(length_flag)[:length_flag] for h in header))
    with open(os.path.join(save_path, 'FailedRuns.txt'), 'w') as f:
        f.write(format_header(header_failed_run) + '\n')
    if results_failed_run:
        with open(os.path.join(save_path, 'FailedRuns.txt'), 'a') as f:
            for row in results_failed_run:
                f.write(format_row(row, header_failed_run) + '\n')
    for filtered_results, path, _, header in output_configs:
        metric_indices_range = range(header.index('global_loss'), header.index('real_csi') + 1)
        for row in filtered_results[:]:
            row_floats = [float(x) if str(x).replace('.', '', 1).isdigit() else np.nan for x in row]
            metrics_values = [row_floats[i] for i in metric_indices_range]
            if any((np.isnan(v) or v <= 0 for v in metrics_values)):
                reasons = [f'{header[i]} is invalid' for i, v in enumerate(row_floats) if i in metric_indices_range and (np.isnan(v) or v <= 0)]
                with open(os.path.join(save_path, 'FailedRuns.txt'), 'a') as f:
                    f.write(format_row([row[0], '; '.join(reasons)], header_failed_run) + '\n')
                filtered_results.remove(row)
    runs_to_retrain, runs_to_rerun_inference = ([], [])
    with open(os.path.join(save_path, 'FailedRuns.txt'), 'r') as f:
        lines = f.readlines()[1:]
    for line in lines:
        if not line.strip():
            continue
        name, reason = (line.strip().split()[0], ' '.join(line.strip().split()[1:]))
        match = re.match('.*_(\\d+)_(\\d+)_(\\d+)-.*', name)
        if match:
            model, n_config, n_try = map(int, match.groups())
            if 'WHICH_LOSS' in reason or 'GLOBAL' in reason:
                runs_to_retrain.append((model, n_config, n_try))
            else:
                runs_to_rerun_inference.append((model, n_config, n_try))
    with open(os.path.join(save_path, 'FailedRuns_Retrain.txt'), 'w') as f:
        f.write('% model n_config n_try\n')
        [f.write(f'{r[0]} {r[1]} {r[2]}\n') for r in runs_to_retrain]
    with open(os.path.join(save_path, 'FailedRuns_Inference.txt'), 'w') as f:
        f.write('% model n_config n_try\n')
        [f.write(f'{r[0]} {r[1]} {r[2]}\n') for r in runs_to_rerun_inference]
    for filtered_results, path, avg_path, header in output_configs:
        if not filtered_results:
            print(f'\nNo valid results for {os.path.basename(path)}')
            continue
        param_cols = [h for h in header if h not in ['name'] + header_common]
        param_indices = [header.index(h) for h in param_cols]
        metric_cols = [h for h in header if h in header_common]
        metric_indices = [header.index(h) for h in metric_cols]
        all_grouped_by_params = {}
        for row in filtered_results:
            params_key = tuple((row[i] for i in param_indices))
            all_grouped_by_params.setdefault(params_key, []).append(row)
        results_to_write = []
        print(f'\n Summary for {os.path.basename(path)}:')
        for params, rows in all_grouped_by_params.items():
            num_found = len(rows)
            print(f'  - For parameters {params}: Found {num_found} valid runs.', end='')
            if num_found < number_of_runs_to_write_per_parameter:
                print(f' (Warning: fewer than the {number_of_runs_to_write_per_parameter} requested)')
            else:
                print()
            results_to_write.extend(rows[:number_of_runs_to_write_per_parameter])
        with open(path, 'w') as f:
            f.write(format_header(header) + '\n')
            for row in results_to_write:
                f.write(format_row(row, header) + '\n')
        print(f'-> Results (max. {number_of_runs_to_write_per_parameter} per configuration) saved to {path}.')
        avg_groups = {}
        for row in results_to_write:
            params_key = tuple((row[i] for i in param_indices))
            metrics_vals = [float(row[i]) if str(row[i]) not in ['nan', 'NaN', 'None'] else np.nan for i in metric_indices]
            avg_groups.setdefault(params_key, []).append(metrics_vals)
        avg_rows = []
        for params, metrics_list in avg_groups.items():
            arr = np.array(metrics_list, dtype=float)
            means = np.nanmean(arr, axis=0)
            stds = np.nanstd(arr, axis=0)
            avg_row = list(params)
            for m, s in zip(means, stds):
                avg_row += [m, s]
            avg_rows.append(avg_row)
        header_avg = param_cols
        for m in metric_cols:
            header_avg += [f'{m}_mean', f'{m}_std']
        with open(avg_path, 'w') as f:
            f.write(format_header(header_avg) + '\n')
            for row in avg_rows:
                f.write(format_row(row, header_avg) + '\n')
        print(f'-> Means and standard deviations for written runs saved to {avg_path}.')
    return (runs_to_retrain, runs_to_rerun_inference)


def plot_output_results_and_detect_outliers_from_files(file_paths, save_paths, which_metrics_to_check, delete_outliers=False, path_of_outliers=None, N_big=10, N_low=10):
    """Detect outliers in result files and generate diagnostic plots."""
    if len(file_paths) != len(save_paths):
        raise ValueError('file_paths and save_paths must have the same length')
    if delete_outliers and (not path_of_outliers or not os.path.isdir(path_of_outliers)):
        raise ValueError('If delete_outliers is True, a valid path_of_outliers must be provided.')
    all_analysis_results = {}
    metrics_full_list = ['global_loss', 'global_mse', 'global_mae', 'global_masked_mse', 'global_masked_mae', 'global_vol_error', 'global_far', 'global_hit', 'global_csi', 'real_loss', 'real_mse', 'real_mae', 'real_masked_mse', 'real_masked_mae', 'real_vol_error', 'real_far', 'real_hit', 'real_csi']
    metrics_to_plot = ['global_mae', 'global_masked_mae', 'global_vol_error', 'global_far', 'global_hit', 'global_csi', 'real_mae', 'real_masked_mae', 'real_vol_error', 'real_far', 'real_hit', 'real_csi']
    for file_path, save_path in zip(file_paths, save_paths):
        if not os.path.isfile(file_path):
            continue
        with open(file_path, 'r') as f:
            lines = f.readlines()
        if len(lines) < 2:
            continue
        header = lines[0].strip().split()
        all_data = np.array([line.strip().split() for line in lines[1:] if line.strip()], ndmin=2)
        names = np.array([line.strip().split()[0] for line in lines[1:] if line.strip()])
        parameters_to_study = [col for col in header if col not in metrics_full_list and col != 'name']
        if not parameters_to_study:
            continue
        param_idx = [header.index(p) for p in parameters_to_study]
        params = np.array([[float(row[i]) for i in param_idx] for row in all_data])
        analysis_for_file = {}
        if len(parameters_to_study) == 1:
            param_values = params[:, 0]
            unique_vals = np.unique(param_values)
            param_name = parameters_to_study[0]
            for metric_to_check in which_metrics_to_check:
                if metric_to_check not in header:
                    continue
                metric_idx_check = header.index(metric_to_check)
                metric_data_full_col = all_data[:, metric_idx_check].astype(float)
                outlier_names_for_metric = []
                big_values_for_metric = []
                low_values_for_metric = []
                for val in unique_vals:
                    group_mask = param_values == val
                    metric_vals_group = metric_data_full_col[group_mask]
                    names_group = names[group_mask]
                    if metric_vals_group.size == 0:
                        continue
                    if len(metric_vals_group) >= 4:
                        q1, q3 = np.percentile(metric_vals_group, [25, 75])
                        iqr = q3 - q1
                        if iqr > 0:
                            lower_bound, upper_bound = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)
                            outlier_mask_group = (metric_vals_group < lower_bound) | (metric_vals_group > upper_bound)
                            outlier_names = names_group[outlier_mask_group]
                            if outlier_names.size > 0:
                                for name in outlier_names:
                                    outlier_names_for_metric.append(f'{name} (at {param_name}={val})')
                    sorted_indices = np.argsort(metric_vals_group)
                    actual_N_low = min(N_low, len(sorted_indices))
                    low_indices = sorted_indices[:actual_N_low]
                    for idx in low_indices:
                        name = names_group[idx]
                        value = metric_vals_group[idx]
                        low_values_for_metric.append(f'{name} (value: {value:.4e}) (at {param_name}={val})')
                    actual_N_big = min(N_big, len(sorted_indices))
                    big_indices = sorted_indices[-actual_N_big:][::-1]
                    for idx in big_indices:
                        name = names_group[idx]
                        value = metric_vals_group[idx]
                        big_values_for_metric.append(f'{name} (value: {value:.4e}) (at {param_name}={val})')
                if outlier_names_for_metric or big_values_for_metric or low_values_for_metric:
                    analysis_for_file[metric_to_check] = {'iqr': outlier_names_for_metric, 'big': big_values_for_metric, 'low': low_values_for_metric}
        all_analysis_results[file_path] = analysis_for_file
        if delete_outliers and analysis_for_file:
            print(f'\n  Searching IQR outlier files to delete in: {path_of_outliers}')
            base_names_to_delete = set()
            for metric, data_dict in analysis_for_file.items():
                outlier_list = data_dict.get('iqr', [])
                if not outlier_list:
                    continue
                for outlier_string in outlier_list:
                    filename_part = outlier_string.split(' (at ')[0]
                    base_name = filename_part.split('-')[0]
                    base_names_to_delete.add(base_name)
            if not base_names_to_delete:
                print('  - No IQR outliers were found for deletion.')
            for base_name in sorted(list(base_names_to_delete)):
                pattern_to_delete = os.path.join(path_of_outliers, f'{base_name}-*')
                files_to_delete = glob.glob(pattern_to_delete)
                if not files_to_delete:
                    print(f"  - No files were found for outlier base '{base_name}'")
                for f_to_delete in files_to_delete:
                    try:
                        os.remove(f_to_delete)
                        print(f'  -  Deleted outlier file: {os.path.basename(f_to_delete)}')
                    except OSError as e:
                        print(f'  -  Error deleting {os.path.basename(f_to_delete)}: {e}')
        metric_plot_idx = [header.index(m) for m in metrics_to_plot if m in header]
        results = np.array([[float(row[i]) for i in metric_plot_idx] for row in all_data])
        if len(parameters_to_study) == 1:
            param_values = params[:, 0]
            unique_vals = np.unique(param_values)
            for j, metric in enumerate([m for m in metrics_to_plot if m in header]):
                means, mins, maxs = ([], [], [])
                for val in unique_vals:
                    metric_vals = results[param_values == val, j]
                    means.append(np.mean(metric_vals))
                    mins.append(np.min(metric_vals))
                    maxs.append(np.max(metric_vals))
                plt.figure(figsize=(8, 5))
                plt.fill_between(unique_vals, np.array(mins, dtype=float), np.array(maxs, dtype=float), color='lightgray', alpha=0.7, label='Range [min, max]')
                plt.plot(unique_vals, np.array(means, dtype=float), 'o-', color='blue', linewidth=2, markersize=6, label='Average')
                plt.xlabel(parameters_to_study[0], fontsize=14)
                plt.xscale('symlog', linthresh=0.0001)
                plt.xticks(fontsize=14)
                plt.ylabel(metric, fontsize=14)
                plt.yticks(fontsize=14)
                plt.grid(True, linestyle='--', alpha=0.5)
                plt.legend()
                plt.tight_layout()
                save_file = save_path + f'{metric}_vs_{parameters_to_study[0]}.png'
                plt.savefig(save_file, dpi=200)
                plt.close()
        elif len(parameters_to_study) == 2:
            p1, p2 = parameters_to_study
            p1_vals, p2_vals = (np.unique(params[:, 0]), np.unique(params[:, 1]))
            for j, metric in enumerate([m for m in metrics_to_plot if m in header]):
                z = np.zeros((len(p2_vals), len(p1_vals)))
                for i1, v1 in enumerate(p1_vals):
                    for i2, v2 in enumerate(p2_vals):
                        mask = (params[:, 0] == v1) & (params[:, 1] == v2)
                        z[i2, i1] = np.mean(results[mask, j]) if np.any(mask) else np.nan
                plt.figure(figsize=(8, 6))
                pcm = plt.pcolormesh(p1_vals, p2_vals, z, cmap='viridis', shading='auto')
                cbar = plt.colorbar(pcm)
                cbar.set_label(metric, rotation=270, labelpad=15)
                plt.xlabel(p1, fontsize=14)
                plt.xticks(p1_vals, fontsize=14)
                plt.ylabel(p2, fontsize=14)
                plt.yticks(p2_vals, fontsize=14)
                min_x_val = np.min(np.abs(p1_vals[p1_vals != 0])) if np.any(p1_vals != 0) else 0.0001
                min_y_val = np.min(np.abs(p2_vals[p2_vals != 0])) if np.any(p2_vals != 0) else 0.0001
                plt.xscale('symlog', linthresh=min_x_val)
                plt.yscale('symlog', linthresh=min_y_val)
                plt.xlim(p1_vals.min(), p1_vals.max())
                plt.ylim(p2_vals.min(), p2_vals.max())
                plt.tight_layout()
                save_file = save_path + f'{metric}_heatmap_{p1}_{p2}.png'
                plt.savefig(save_file, dpi=200)
                plt.close()
    return all_analysis_results


def plot_alpha_omega_comparison(file_paths, save_paths):
    """Plot model metrics as a function of alpha and omega parameters."""
    metrics_full_list = ['global_loss', 'global_mse', 'global_mae', 'global_masked_mse', 'global_masked_mae', 'global_vol_error', 'global_far', 'global_hit', 'global_csi', 'real_loss', 'real_mse', 'real_mae', 'real_masked_mse', 'real_masked_mae', 'real_vol_error', 'real_far', 'real_hit', 'real_csi']
    metrics_to_plot = ['global_mae', 'global_masked_mae', 'global_vol_error', 'global_far', 'global_hit', 'global_csi', 'real_mae', 'real_masked_mae', 'real_vol_error', 'real_far', 'real_hit', 'real_csi']
    all_file_data = []
    param_name_global = None
    for file_path in file_paths:
        if not os.path.isfile(file_path):
            print(f'Warning: Not found the file {file_path}, skipping.')
            continue
        with open(file_path, 'r') as f:
            lines = f.readlines()
        if len(lines) < 2:
            continue
        header = lines[0].strip().split()
        all_data = np.array([line.strip().split() for line in lines[1:] if line.strip()], ndmin=2)
        parameters_to_study = [col for col in header if col not in metrics_full_list and col != 'name']
        if len(parameters_to_study) != 1:
            print(f'Warning: File {file_path} does not define exactly one parameter. It will be skipped.')
            continue
        current_param_name = parameters_to_study[0]
        if param_name_global is None:
            param_name_global = current_param_name
        elif param_name_global != current_param_name:
            print(f"Warning: Parameter '{current_param_name}' in {os.path.basename(file_path)} differs from the first ('{param_name_global}').")
            print(f"           Using '{param_name_global}' as the label for the X-axis.")
        param_idx = header.index(current_param_name)
        params = np.array([float(row[param_idx]) for row in all_data])
        metric_plot_idx = [header.index(m) for m in metrics_to_plot if m in header]
        results = np.array([[float(row[i]) for i in metric_plot_idx] for row in all_data])
        param_values = params
        unique_vals = np.unique(param_values)
        metrics_data_for_file = {}
        for j, metric in enumerate([m for m in metrics_to_plot if m in header]):
            means, mins, maxs = ([], [], [])
            for val in unique_vals:
                metric_vals = results[param_values == val, j]
                if metric_vals.size > 0:
                    means.append(np.mean(metric_vals))
                    mins.append(np.min(metric_vals))
                    maxs.append(np.max(metric_vals))
                else:
                    means.append(np.nan)
                    mins.append(np.nan)
                    maxs.append(np.nan)
            metrics_data_for_file[metric] = {'mean': np.array(means, dtype=float), 'min': np.array(mins, dtype=float), 'max': np.array(maxs, dtype=float)}
        legend_name = os.path.basename(file_path).split('.')[0]
        all_file_data.append({'legend_name': legend_name, 'x_values': unique_vals, 'metrics': metrics_data_for_file})
    if not all_file_data:
        print('No valid data were processed. No plots will be generated.')
        return
    print(f'\n Generating comparison plots with prefix: {save_paths}')
    metrics_to_iterate = all_file_data[0]['metrics'].keys()
    for metric in metrics_to_iterate:
        plt.figure(figsize=(8, 5))
        for file_data in all_file_data:
            if metric in file_data['metrics']:
                x_vals = file_data['x_values']
                stats = file_data['metrics'][metric]
                means = stats['mean']
                mins = stats['min']
                maxs = stats['max']
                label = file_data['legend_name']
                plot_line = plt.plot(x_vals, means, 'o-', linewidth=2, markersize=6, label=label)
                line_color = plot_line[0].get_color()
                plt.fill_between(x_vals, mins, maxs, color=line_color, alpha=0.2, label=None)
        plt.xlabel(param_name_global if param_name_global else 'Parameter', fontsize=14)
        plt.xscale('symlog', linthresh=0.0001)
        plt.xticks(fontsize=14)
        plt.ylabel(metric, fontsize=14)
        plt.yticks(fontsize=14)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.legend()
        plt.tight_layout()
        save_file = save_paths + f'{metric}_comparison.png'
        plt.savefig(save_file, dpi=200)
        plt.close()
        print(f'  - Plot saved: {save_file}')
    print('--- Plotting process completed. ---')


def print_analysis_list(title, string_list, param_name_guess='parameter'):
    """Print a formatted list of analysis entries."""
    if not string_list:
        print(f'    {title}: None.')
        return
    print(f'    {title}:')
    grouped_items = defaultdict(list)
    param_name_found = param_name_guess
    param_regex = re.compile('\\(at (.+?)=([\\d.e-]+)\\)')
    name_regex = re.compile('^(.*?)\\s\\(')
    for s in string_list:
        param_match = param_regex.search(s)
        name_match = name_regex.search(s)
        if param_match and name_match:
            param_name, value_str = param_match.groups()
            param_name_found = param_name
            param_value = float(value_str)
            display_name = name_match.group(1).strip()
            grouped_items[param_value].append(display_name)
        else:
            grouped_items['_unknown_format'].append(s)
    sorted_param_values = sorted([k for k in grouped_items.keys() if k != '_unknown_format'])
    for param_value in sorted_param_values:
        names_list = grouped_items[param_value]
        print(f'      - For {param_name_found} = {param_value}:')
        for name in names_list:
            print(f'        - {name}')
    if '_unknown_format' in grouped_items:
        print(f'      - With unrecognized format:')
        for name in grouped_items['_unknown_format']:
            print(f'        - {name}')


def delete_outputs(directories_outputs, bases_file_path):
    """Delete output files associated with selected model runs."""
    if isinstance(directories_outputs, str):
        directories_outputs = [directories_outputs]
    base_names_to_delete = set()
    try:
        with open(bases_file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                hyphen_index = line.find('-')
                if hyphen_index != -1:
                    base_name = line[:hyphen_index + 1]
                    base_names_to_delete.add(base_name)
                else:
                    print(f"Warning: line '{line}' in {bases_file_path} ignored because no hyphen was found.")
    except FileNotFoundError:
        print(f'Error: Could not find the base file: {bases_file_path}')
        return
    except Exception as e:
        print(f' Error reading the file {bases_file_path}: {e}')
        return
    if not base_names_to_delete:
        print(f"The file '{bases_file_path}' was empty or did not contain valid lines. Nothing was deleted.")
        return
    print(f'Base prefixes to delete: {sorted(list(base_names_to_delete))}')
    total_deleteds = 0
    for directory in directories_outputs:
        if not os.path.isdir(directory):
            print(f"Error: directory '{directory}' does not exist or is not a directory. Skipping.")
            continue
        print(f'\n Checking directory: {directory}')
        for base_name in sorted(list(base_names_to_delete)):
            pattern_to_delete = os.path.join(directory, f'{base_name}*')
            files_to_delete = glob.glob(pattern_to_delete)
            if not files_to_delete:
                pass
            for f_to_delete in files_to_delete:
                try:
                    os.remove(f_to_delete)
                    print(f'  -  Deleted file: {os.path.basename(f_to_delete)}')
                    total_deleteds += 1
                except OSError as e:
                    print(f'  -  Error deleting {os.path.basename(f_to_delete)}: {e}')
    print(f'\n--- Process completed. Total deleted files: {total_deleteds} ---')


def extract_bicubic_and_subgrid_metrics_from_logs(subgrid_files, bicubic_files, number_of_samples_max=None):
    """Extract bicubic and subgrid benchmark metrics from log files."""
    results = {'mae_global_bicubic': [], 'masked_mae_global_bicubic': [], 'vol_err_global_bicubic': [], 'csi_global_bicubic': [], 'mae_real_bicubic': [], 'masked_mae_real_bicubic': [], 'vol_err_real_bicubic': [], 'csi_real_bicubic': [], 'mae_global_subgrid': [], 'masked_mae_global_subgrid': [], 'vol_err_global_subgrid': [], 'csi_global_subgrid': [], 'mae_real_subgrid': [], 'masked_mae_real_subgrid': [], 'vol_err_real_subgrid': [], 'csi_real_subgrid': []}

    # Uses the module-level _parse_file.
    def _process_and_filter_list(file_list):
        """Filter analysis records according to metric and outlier criteria."""
        simulations_data = []
        for file in file_list:
            parsed_data = _parse_file(file)
            if parsed_data:
                simulations_data.append(parsed_data)
        if number_of_samples_max is None or not simulations_data:
            return simulations_data

        def get_csi_safe(sim):
            """Compute CSI while handling empty denominators safely."""
            csi = sim.get('csi_global')
            return csi if csi is not None else -1.0
        sorted_simulations = sorted(simulations_data, key=get_csi_safe, reverse=True)
        print(f'Filtering {len(simulations_data)} simulations to the best {number_of_samples_max} by global CSI.')
        return sorted_simulations[:number_of_samples_max]
    processed_bicubic_data = _process_and_filter_list(bicubic_files)
    for parsed_data in processed_bicubic_data:
        results['mae_global_bicubic'].append(parsed_data.get('mae_global'))
        results['masked_mae_global_bicubic'].append(parsed_data.get('masked_mae_global'))
        results['vol_err_global_bicubic'].append(parsed_data.get('vol_err_global'))
        results['csi_global_bicubic'].append(parsed_data.get('csi_global'))
        results['mae_real_bicubic'].append(parsed_data.get('mae_real'))
        results['masked_mae_real_bicubic'].append(parsed_data.get('masked_mae_real'))
        results['vol_err_real_bicubic'].append(parsed_data.get('vol_err_real'))
        results['csi_real_bicubic'].append(parsed_data.get('csi_real'))
    processed_subgrid_data = _process_and_filter_list(subgrid_files)
    for parsed_data in processed_subgrid_data:
        results['mae_global_subgrid'].append(parsed_data.get('mae_global'))
        results['masked_mae_global_subgrid'].append(parsed_data.get('masked_mae_global'))
        results['vol_err_global_subgrid'].append(parsed_data.get('vol_err_global'))
        results['csi_global_subgrid'].append(parsed_data.get('csi_global'))
        results['mae_real_subgrid'].append(parsed_data.get('mae_real'))
        results['masked_mae_real_subgrid'].append(parsed_data.get('masked_mae_real'))
        results['vol_err_real_subgrid'].append(parsed_data.get('vol_err_real'))
        results['csi_real_subgrid'].append(parsed_data.get('csi_real'))
    return results


def plot_comparison_bicubic_vs_subgrid(global_bicubic, global_subgrid, real_bicubic, real_subgrid, save_path='.'):
    """Plot a comparison between bicubic and classical subgrid baselines."""
    os.makedirs(save_path, exist_ok=True)
    metrics = list(global_bicubic.keys())
    for metric in metrics:
        fig_global, ax_global = plt.subplots(figsize=(6, 5))
        gb_data = global_bicubic.get(metric, [])
        gs_data = global_subgrid.get(metric, [])
        x_bicubic_g = np.random.normal(0, 0.04, size=len(gb_data))
        x_subgrid_g = np.random.normal(1, 0.04, size=len(gs_data))
        ax_global.scatter(x_bicubic_g, gb_data, alpha=0.7, color='coral', edgecolor='k', linewidth=0.5, s=80, label='Bicubic')
        ax_global.scatter(x_subgrid_g, gs_data, alpha=0.7, color='dodgerblue', edgecolor='k', linewidth=0.5, s=80, label='Subgrid')
        if len(gb_data) > 0:
            mean_gb = np.nanmean(gb_data)
            ax_global.axhline(y=mean_gb, color='coral', linestyle='--', linewidth=2, label='Mean Bicubic')
        if len(gs_data) > 0:
            mean_gs = np.nanmean(gs_data)
            ax_global.axhline(y=mean_gs, color='dodgerblue', linestyle='--', linewidth=2, label='Mean Subgrid')
        ax_global.set_ylabel(metric, fontsize=14, weight='bold')
        ax_global.set_xticks([0, 1])
        ax_global.set_xticklabels(['Bicubic', 'Subgrid'], fontsize=12)
        ax_global.grid(True, linestyle='--', alpha=0.6, axis='y')
        ax_global.legend(fontsize=10)
        clean_metric_name = metric.replace(' ', '_').replace('(', '').replace(')', '').replace('%', 'perc')
        filename_global = f'comparison_BI_SG_global_{clean_metric_name}.png'
        full_path_global = os.path.join(save_path, filename_global)
        plt.tight_layout()
        plt.savefig(full_path_global, dpi=150)
        plt.close(fig_global)
        fig_real, ax_real = plt.subplots(figsize=(6, 5))
        rb_data = real_bicubic.get(metric, [])
        rs_data = real_subgrid.get(metric, [])
        x_bicubic_r = np.random.normal(0, 0.04, size=len(rb_data))
        x_subgrid_r = np.random.normal(1, 0.04, size=len(rs_data))
        ax_real.scatter(x_bicubic_r, rb_data, alpha=0.7, color='coral', edgecolor='k', linewidth=0.5, s=80, label='Bicubic')
        ax_real.scatter(x_subgrid_r, rs_data, alpha=0.7, color='dodgerblue', edgecolor='k', linewidth=0.5, s=80, label='Subgrid')
        if len(rb_data) > 0:
            mean_rb = np.nanmean(rb_data)
            ax_real.axhline(y=mean_rb, color='coral', linestyle='--', linewidth=2, label='Mean Bicubic')
        if len(rs_data) > 0:
            mean_rs = np.nanmean(rs_data)
            ax_real.axhline(y=mean_rs, color='dodgerblue', linestyle='--', linewidth=2, label='Mean Subgrid')
        ax_real.set_ylabel(metric, fontsize=14, weight='bold')
        ax_real.set_xticks([0, 1])
        ax_real.set_xticklabels(['Bicubic', 'Subgrid'], fontsize=12)
        ax_real.grid(True, linestyle='--', alpha=0.6, axis='y')
        ax_real.legend(fontsize=10)
        filename_real = f'comparison_BI_SG_real_{clean_metric_name}.png'
        full_path_real = os.path.join(save_path, filename_real)
        plt.tight_layout()
        plt.savefig(full_path_real, dpi=150)
        plt.close(fig_real)


def _parse_file(filepath):
    """Parse a metrics file into headers and numeric data."""
    metrics = {}
    try:
        with open(filepath, 'r') as f:
            content = f.read()
    except FileNotFoundError:
        print(f'  Warning: File not found: {filepath}')
        return None
    time_match = re.search('Total training time:.*?\\((\\d+\\.\\d+)\\s+minutes\\)', content)
    if time_match:
        metrics['time'] = round(float(time_match.group(1)), 2)
    global_match = re.search('=== Global Test Results ===(.+?)===========================', content, re.DOTALL)
    real_match = re.search('=== Real Case Results ===(.+?)===========================', content, re.DOTALL)
    if global_match:
        block = global_match.group(1)
        mae_match = re.search('MAE:\\s+([\\d.]+)', block)
        masked_mae_match = re.search('Masked MAE:\\s+([\\d.]+)', block)
        vol_err_match = re.search('Volume Rel Error.*?\\(%\\):\\s+([\\d.]+)', block)
        csi_match = re.search('Threshold.*CSI=([\\d.]+)%', block)
        if mae_match:
            metrics['mae_global'] = float(mae_match.group(1)) * 100
        if masked_mae_match:
            metrics['masked_mae_global'] = float(masked_mae_match.group(1)) * 100
        if vol_err_match:
            metrics['vol_err_global'] = float(vol_err_match.group(1))
        if csi_match:
            metrics['csi_global'] = float(csi_match.group(1))
    if real_match:
        block = real_match.group(1)
        mae_match = re.search('MAE:\\s+([\\d.]+)', block)
        masked_mae_match = re.search('Masked MAE:\\s+([\\d.]+)', block)
        vol_err_match = re.search('Volume Rel Error.*?\\(%\\):\\s+([\\d.]+)', block)
        csi_match = re.search('Threshold.*CSI=([\\d.]+)%', block)
        if mae_match:
            metrics['mae_real'] = float(mae_match.group(1)) * 100
        if masked_mae_match:
            metrics['masked_mae_real'] = float(masked_mae_match.group(1)) * 100
        if vol_err_match:
            metrics['vol_err_real'] = float(vol_err_match.group(1))
        if csi_match:
            metrics['csi_real'] = float(csi_match.group(1))
    return metrics


def extract_study_metrics(log_files_dict, save_path, number_of_samples_max=50, compute_average_of_averages=False):
    """Extract study-level metrics from result files."""
    metric_keys = ['time', 'mae_global', 'masked_mae_global', 'vol_err_global', 'csi_global', 'mae_real', 'masked_mae_real', 'vol_err_real', 'csi_real']
    final_results = {key: defaultdict(list) for key in metric_keys}
    for group_name, file_list in log_files_dict.items():
        print(f'Processing group: {group_name} ({len(file_list)} files)')
        group_simulations = []
        for file in file_list:
            parsed_data = _parse_file(file)
            if parsed_data:
                group_simulations.append({'filepath': file, 'metrics': parsed_data})
        if not group_simulations:
            print(f'  -> No valid data were found for {group_name}.')
            continue

        def get_csi_safe(sim_wrapper):
            """Compute CSI while handling empty denominators safely."""
            csi = sim_wrapper['metrics'].get('csi_real')
            return csi if csi is not None else -1.0
        sorted_simulations = sorted(group_simulations, key=get_csi_safe, reverse=True)
        top_n_simulations = sorted_simulations[:number_of_samples_max]
        os.makedirs(save_path, exist_ok=True)
        clean_group_name = group_name.replace(' ', '_').replace('=', '')
        output_txt_path = os.path.join(save_path, f'top_{number_of_samples_max}_files_{clean_group_name}.txt')
        try:
            with open(output_txt_path, 'w') as f:
                f.write(f'# Top {len(top_n_simulations)} files for: {group_name}\n')
                for sim_wrapper in top_n_simulations:
                    filename = os.path.basename(sim_wrapper['filepath'])
                    f.write(f'{filename}\n')
        except Exception as e:
            print(f'-> Error saving list files: {e}')
        for sim_wrapper in top_n_simulations:
            sim_dict = sim_wrapper['metrics']
            for key in metric_keys:
                val = sim_dict.get(key)
                final_results[key][group_name].append(val)
    print('\n Computing means and saving summaries...')
    computed_means = {key: {} for key in metric_keys}
    avg_file_path = os.path.join(save_path, 'metrics_averages_per_group.txt')
    try:
        with open(avg_file_path, 'w') as f:
            f.write(f'=== SUMMARY OF MEANS (Top {number_of_samples_max} samples) ===\n')
            f.write('Average values for each metric and group.\n\n')
            for metric in metric_keys:
                f.write(f'--- {metric.upper()} ---\n')
                groups_for_metric = final_results[metric]
                for group_name, values in groups_for_metric.items():
                    clean_values = [v for v in values if v is not None]
                    if clean_values:
                        mean_val = np.mean(clean_values)
                        computed_means[metric][group_name] = mean_val
                        f.write(f'  {group_name}: {mean_val:.6f}\n')
                    else:
                        f.write(f'  {group_name}: N/A (No valid data)\n')
                f.write('\n')
        print(f'-> Group means saved to: {avg_file_path}')
    except Exception as e:
        print(f'-> Error saving means by group: {e}')
    if compute_average_of_averages:
        avg_avg_file_path = os.path.join(save_path, 'metrics_global_average_of_averages.txt')
        try:
            with open(avg_avg_file_path, 'w') as f:
                f.write('=== MEAN OF MEANS (GLOBAL AVERAGE) ===\n')
                f.write('Arithmetic average of the means for each group.\n')
                f.write(f'Groups considered: {list(log_files_dict.keys())}\n\n')
                f.write(f"{'METRIC':<25} | {'MEAN OF MEANS':<15}\n")
                f.write('-' * 45 + '\n')
                for metric in metric_keys:
                    group_means_list = list(computed_means[metric].values())
                    if group_means_list:
                        avg_of_avgs = np.mean(group_means_list)
                        f.write(f'{metric:<25} | {avg_of_avgs:.6f}\n')
                    else:
                        f.write(f'{metric:<25} | N/A\n')
            print(f'-> Mean of means saved to: {avg_avg_file_path}')
        except Exception as e:
            print(f'-> Error saving mean of means: {e}')
    final_results_dict = {key: dict(value) for key, value in final_results.items()}
    return final_results_dict


def plot_study_comparison(results_dict, save_path='.', metric_name_map=None, name_of_images='comparison', max_groups_per_plot=10, global_real_comparison=False):
    """Plot comparisons across study configurations."""
    os.makedirs(save_path, exist_ok=True)
    if metric_name_map is None:
        metric_name_map = {}
    COMPARISON_METRICS = ['mae', 'masked_mae', 'vol_err', 'csi']
    all_metric_keys = list(results_dict.keys())
    if global_real_comparison:
        metrics_to_plot_individual = [k for k in all_metric_keys if k not in (m + '_global' for m in COMPARISON_METRICS) and k not in (m + '_real' for m in COMPARISON_METRICS)]
    else:
        metrics_to_plot_individual = all_metric_keys
    for metric_key in metrics_to_plot_individual:
        group_data_dict = results_dict.get(metric_key, {})
        all_group_names = list(group_data_dict.keys())
        if not all_group_names:
            continue
        for i_chunk, start_index in enumerate(range(0, len(all_group_names), max_groups_per_plot)):
            group_names_chunk = all_group_names[start_index:start_index + max_groups_per_plot]
            if not group_names_chunk:
                continue
            width = max(6, 1.5 * len(group_names_chunk))
            fig, ax = plt.subplots(figsize=(width, 5))
            for i_local, group_name in enumerate(group_names_chunk):
                data = [d for d in group_data_dict[group_name] if d is not None]
                if not data:
                    continue
                color = plt.cm.tab10(i_local % 10)
                x_jitter = np.random.normal(i_local, 0.04, size=len(data))
                ax.scatter(x_jitter, data, alpha=0.7, color=color, edgecolor='k', linewidth=0.5, s=80, marker='o', zorder=3)
                mean_val = np.nanmean(data)
                ax.plot([i_local - 0.4, i_local + 0.4], [mean_val, mean_val], color=color, linestyle='--', linewidth=2.5, zorder=2)
            display_name = metric_name_map.get(metric_key, metric_key.replace('_', ' ').title())
            ax.set_ylabel(display_name, fontsize=14)
            ax.set_xticks(range(len(group_names_chunk)))
            ax.set_xticklabels(group_names_chunk, fontsize=12, rotation=10)
            ax.grid(True, linestyle='--', alpha=0.6, axis='y')
            suffix = f'_part_{i_chunk + 1}' if len(all_group_names) > max_groups_per_plot else ''
            filename = f'{name_of_images}_{metric_key}{suffix}.png'
            full_path = os.path.join(save_path, filename)
            plt.tight_layout()
            plt.savefig(full_path, dpi=150)
            plt.close(fig)
    if global_real_comparison:
        for base_metric in COMPARISON_METRICS:
            key_global = f'{base_metric}_global'
            key_real = f'{base_metric}_real'
            if key_global not in all_metric_keys or key_real not in all_metric_keys:
                continue
            group_data_global = results_dict[key_global]
            group_data_real = results_dict[key_real]
            all_group_names = list(group_data_global.keys())
            if not all_group_names:
                continue
            for i_chunk, start_index in enumerate(range(0, len(all_group_names), max_groups_per_plot)):
                group_names_chunk = all_group_names[start_index:start_index + max_groups_per_plot]
                if not group_names_chunk:
                    continue
                display_name = metric_name_map.get(base_metric, base_metric.replace('_', ' ').title())
                title_suffix = ' (Global vs. Real)'
                width = max(6, 1.5 * len(group_names_chunk))
                fig, ax = plt.subplots(figsize=(width, 5))
                handle_g = Line2D([0], [0], color='gray', marker='o', linestyle='None', markersize=8, label='Mean Global')
                handle_r = Line2D([0], [0], color='gray', marker='x', linestyle='None', markersize=8, label='Mean Real')
                legend_handles = [handle_g, handle_r]
                for i_local, group_name in enumerate(group_names_chunk):
                    data_global = [d for d in group_data_global[group_name] if d is not None]
                    data_real = [d for d in group_data_real[group_name] if d is not None]
                    if not data_global and (not data_real):
                        continue
                    color = plt.cm.tab10(i_local % 10)
                    if data_global:
                        ax.scatter(np.random.normal(i_local, 0.04, size=len(data_global)), data_global, alpha=0.8, color=color, edgecolor='k', linewidth=0.8, s=80, marker='o', zorder=3)
                        mean_val_g = np.nanmean(data_global)
                        ax.plot([i_local - 0.4, i_local + 0.4], [mean_val_g, mean_val_g], color=color, linestyle='-', linewidth=2.5, zorder=2)
                    if data_real:
                        ax.scatter(np.random.normal(i_local, 0.04, size=len(data_real)), data_real, alpha=0.7, color=color, linewidth=1.5, s=100, marker='x', zorder=3)
                        mean_val_r = np.nanmean(data_real)
                        ax.plot([i_local - 0.4, i_local + 0.4], [mean_val_r, mean_val_r], color=color, linestyle='--', linewidth=2.5, zorder=2)
                ax.set_ylabel(display_name + title_suffix, fontsize=14, weight='bold')
                ax.set_xticks(range(len(group_names_chunk)))
                ax.set_xticklabels(group_names_chunk, fontsize=12, rotation=10)
                ax.grid(True, linestyle='--', alpha=0.6, axis='y')
                ax.legend(handles=legend_handles, fontsize=10, loc='upper right')
                suffix = f'_part_{i_chunk + 1}' if len(all_group_names) > max_groups_per_plot else ''
                filename = f'{name_of_images}_{base_metric}_Global_Real{suffix}.png'
                full_path = os.path.join(save_path, filename)
                plt.tight_layout()
                plt.savefig(full_path, dpi=150)
                plt.close(fig)
    print(f'\n Comparison plots saved to: {os.path.abspath(save_path)}')


def plot_model_metrics(model_metrics: list[str], labels: list[str], save_path: str, plot_averages: bool):
    """Plot selected metrics for each model configuration."""
    if len(model_metrics) != len(labels):
        raise ValueError("The 'model_metrics' and 'labels' lists must have the same length.")
    try:
        os.makedirs(save_path, exist_ok=True)
    except Exception as e:
        print(f'Error creating the output directory: {e}')
        return
    fig_mae, ax_mae = plt.subplots(figsize=(14, 4))
    fig_csi, ax_csi = plt.subplots(figsize=(14, 4))
    axins_csi = inset_axes(ax_csi, width='30%', height='60%', loc='lower center', borderpad=2.5)
    required_colors = ['#1f77b4', '#d62728', '#2ca02c', 'orange', 'cyan', 'purple', 'brown', 'pink', 'gray', 'cyan']
    markers = ['o', 's', '^', 'D', 'v', 'P', 'X', '*', '<', '>']
    for idx, (file_path, label) in enumerate(zip(model_metrics, labels)):
        try:
            data = np.loadtxt(file_path, comments='#', usecols=(0, 1, 2))
            time_steps = data[:, 0]
            time_h = time_steps / 2.0
            mae_cm = data[:, 1] * 100.0
            csi_percent = data[:, 2] * 100.0
            current_color = required_colors[idx % len(required_colors)]
            current_marker = markers[idx % len(markers)]
            ax_mae.plot(time_h, mae_cm, label=label, color=current_color, linewidth=2, marker=current_marker, markevery=5, markersize=6)
            if plot_averages:
                ax_mae.axhline(y=np.nanmean(mae_cm), color='red', linestyle='--', linewidth=2, alpha=0.7, label=f'Mean value: {np.nanmean(mae_cm):.2f} cm')
            ax_csi.plot(time_h, csi_percent, label=label, color=current_color, linewidth=2, marker=current_marker, markevery=1, markersize=5)
            axins_csi.plot(time_h, csi_percent, color=current_color, linewidth=2, marker=current_marker, markevery=1, markersize=10)
            if plot_averages:
                ax_csi.axhline(y=np.nanmean(csi_percent), color='red', linestyle='--', linewidth=2, alpha=0.7, label=f'Mean value: {np.nanmean(csi_percent):.2f} %')
                ax_csi.axhline(y=np.nanmean(csi_percent[15:]), color='red', linestyle=':', linewidth=2, alpha=0.7, label=f'Mean from hour 8: {np.nanmean(csi_percent[15:]):.2f} %')
            print(f'Processed successfully: {label} ({os.path.basename(file_path)})')
        except FileNotFoundError:
            print(f'[ERROR] File not found: {file_path}. Skipping.')
        except IndexError:
            print(f'[ERROR] Insufficient data or incorrect format in: {file_path}. At least 3 columns were expected.')
        except Exception as e:
            print(f'[ERROR] Unexpected error while processing {file_path}: {e}')
    axins_csi.set_xlim(0, 5)
    all_y_zoom = []
    for file_path in model_metrics:
        data = np.loadtxt(file_path, comments='#', usecols=(0, 1, 2))
        time_h = data[:, 0] / 2.0
        csi_percent = data[:, 2] * 100.0
        mask = (time_h >= 0) & (time_h <= 5)
        all_y_zoom.extend(csi_percent[mask])
    axins_csi.set_ylim(min(all_y_zoom) - 2, max(all_y_zoom) + 2)
    axins_csi.yaxis.set_major_locator(plt.MultipleLocator(10))
    axins_csi.grid(True, linestyle='--', alpha=0.5)
    axins_csi.tick_params(axis='both', labelsize=14)
    mark_inset(ax_csi, axins_csi, loc1=2, loc2=4, fc='none', ec='0.5')
    ax_mae.set_xlabel('Time (h)', fontsize=16)
    ax_mae.set_ylabel('MAE (cm)', fontsize=16)
    ax_mae.tick_params(axis='y', labelsize=16)
    ax_mae.tick_params(axis='x', labelsize=16)
    ax_mae.legend(loc='best', frameon=True, shadow=True, fancybox=True, fontsize=16)
    ax_mae.grid(True, linestyle='--', alpha=0.7)
    mae_output_file = os.path.join(save_path, 'MAE_vs_Time.png')
    fig_mae.savefig(mae_output_file, bbox_inches='tight')
    print(f'Plot MAE saved to: {mae_output_file}')
    plt.close(fig_mae)
    ax_csi.set_xlabel('Time (h)', fontsize=16)
    ax_csi.set_ylabel('CSI (%)', fontsize=16)
    ax_csi.yaxis.set_major_locator(plt.MultipleLocator(10))
    ax_csi.tick_params(axis='y', labelsize=16)
    ax_csi.tick_params(axis='x', labelsize=16)
    ax_csi.grid(True, linestyle='--', alpha=0.7)
    csi_output_file = os.path.join(save_path, 'CSI_vs_Time.png')
    fig_csi.savefig(csi_output_file, bbox_inches='tight')
    print(f'Plot CSI saved to: {csi_output_file}')
    plt.close(fig_csi)


def compute_rain_x_time_x_surface_in_runoff_map(path_runoff_map, path_hyetographs, cellsize_in_m):
    """Compute rainfall volume contributions from runoff maps and hyetographs."""
    runoff_map = np.loadtxt(path_runoff_map, dtype=int)
    max_label = runoff_map.max()
    counts = np.bincount(runoff_map.flatten(), minlength=max_label + 1)
    with open(path_hyetographs, 'r') as f:
        lines = f.readlines()
    data = [line.strip() for line in lines if not line.strip().startswith('%')]
    hyeto_data = np.genfromtxt(data, delimiter=',')
    if hyeto_data.ndim == 1:
        hyeto_data = hyeto_data[np.newaxis, :]
    times = hyeto_data[:, 0]
    hyetographs = hyeto_data[:, 1:]
    integrals = np.trapz(hyetographs, x=times, axis=0)
    assert len(counts) == hyetographs.shape[1], f'counts ({len(counts)}) and hyetographs ({hyetographs.shape[1]}) must have the same length'
    print('Counts:', counts)
    print('Integrals:', integrals)
    product = [counts[i] * integrals[i] * cellsize_in_m * cellsize_in_m for i in range(len(counts))]
    print('Product of rain*time*surface for each zone:', product)
    print('Sum of all zones (mm*m2):', sum(product))


def create_constant_rainfall_hyetographs(rain_intensities, duration, output_filepath):
    """Plot constant rainfall hyetographs for several intensities."""
    plt.figure(figsize=(10, 7))
    time = list(range(duration + 1))
    for intensity in rain_intensities:
        plt.plot(time, [intensity] * len(time), label=f'{intensity} mm/h', linewidth=3)
    plt.xlabel('Time (h)', fontsize=14)
    plt.ylabel('Rain intensity (mm/h)', fontsize=14)
    plt.title('Constant Rainfall Hyetographs', fontsize=16)
    plt.legend(title='Intensity', loc='upper right', fontsize=14, title_fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.savefig(output_filepath, dpi=300)
    plt.close()
    print(f'Plot saved to {output_filepath}')


def plot_metrics(path_pkl, metrics, savepath='metrics_evolution.png'):
    """Plot selected training metrics stored in a pickle file."""
    with open(path_pkl, 'rb') as f:
        content_data = pickle.load(f)
    if isinstance(content_data, dict):
        keys = list(content_data.keys())
        num_epochs = len(content_data[keys[0]])
        epochs = list(range(1, num_epochs + 1))
    elif isinstance(content_data, list) and len(content_data) > 0 and isinstance(content_data[0], dict):
        keys = list(content_data[0].keys())
        num_epochs = len(content_data)
        epochs = list(range(1, num_epochs + 1))
    else:
        print('Unsupported pickle file format.')
        return
    plt.figure()
    label_map = {'val_loss': 'Validation loss', 'val_loss_sync': 'Validation loss', 'loss_sync': 'Training loss', 'loss': 'Training loss'}
    for metric in metrics:
        if metric not in keys:
            print(f"Metric '{metric}' not found in the data.")
            continue
        if isinstance(content_data, dict):
            values = content_data[metric]
        else:
            values = [d.get(metric, None) for d in content_data]
        label = label_map.get(metric, metric)
        plt.plot(epochs, values, label=label, linewidth=3)
    plt.xlabel('Epoch', fontsize=18)
    plt.ylabel('Metrics', fontsize=18)
    plt.yscale('log')
    plt.grid(True)
    plt.legend(fontsize=18)
    plt.tick_params(axis='both', which='major', labelsize=18)
    plt.gcf().set_size_inches(12, 6)
    plt.tight_layout()
    os.makedirs(os.path.dirname(savepath), exist_ok=True)
    plt.savefig(savepath, bbox_inches='tight')
    plt.close()
    print(f'Metrics plot saved to {savepath}')
