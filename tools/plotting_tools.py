from spectral_connectivity import Multitaper, Connectivity
from scipy.stats import zscore
import plotly.graph_objects as go
import plotly.express as px
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import sys
import seaborn as sns
from scipy.stats import mannwhitneyu
from scipy.stats import ranksums
from scipy.special import comb
import scipy.stats as st
from scipy import stats
from statsmodels.stats.multitest import multipletests

sys.path.append("../tools")
from data_tools import *

def add_significance(x_positions, max_median, height_offset=0.05):
    y_max = max_median
    y_pos = y_max + height_offset
    plt.plot(x_positions, [y_pos, y_pos], color='black')
    plt.text(np.mean(x_positions), y_pos + .02, '*', ha='center')

def bar_plot_PSD_ratio(spects_list, labels, subject_name, colors=None):
    """
    Plot Median PSD Ratios under different conditions for a given subject.

    Parameters:
    spects_list (list of numpy.ndarray): A list containing 3D arrays for different conditions.
    labels (list of str): Labels corresponding to each condition.
    colors (list of str): Colors for each condition.
    subject_name (str): The name of the subject.

    Returns:
    None: The function will plot the median PSD ratios.
    """

    # Calculate the PSD ratio for different time periods and conditions
    all_data = []
    all_labels = []
    all_periods = []
    for spects, label in zip(spects_list, labels):
        during_ratio = (spects[:, :, 10+3:27-1].mean(-1) / spects[:, :, 0:9].mean(-1).mean(0)).mean(-1)   
        after_ratio = (spects[:, :, 28+3:45-1].mean(-1) / spects[:, :, 0:9].mean(-1).mean(0)).mean(-1) 

        all_data.extend([during_ratio, after_ratio])
        all_labels.extend([label] * (during_ratio.size + after_ratio.size))
        all_periods.extend(['During'] * during_ratio.size + ['After'] * after_ratio.size)
    
    df = pd.DataFrame({
        'PSD Ratio': np.concatenate(all_data),
        'Condition': all_labels,
        'Time Period': all_periods
    })
    
    # Plotting
    plt.figure(figsize=(5, 3))
    sns.barplot(data=df, x='Time Period', y='PSD Ratio', hue='Condition', palette=colors, estimator=np.median, capsize=.1)
    plt.yscale('log')
    plt.title(f'Subject {subject_name}: Median PSD Ratios under Different Conditions')
    plt.ylabel('Median PSD Ratio Value')
    max_median = df.groupby(['Time Period', 'Condition'])['PSD Ratio'].agg(np.median).max()
    height_offset_increment = 0.05
    current_height_offset = 0.05  # Initialize offset

    # Calculate the new Bonferroni correction based on the number of comparisons
    num_groups = len(all_data)
    alpha = 0.05 / comb(num_groups, 2)  # Choose 2
    
    for i in range(len(all_data)):
        for j in range(i+1, len(all_data)):
            print(str(i)+ ", " + str(j))

            _, p_val = ranksums(all_data[i], all_data[j])
            print(p_val<alpha)
            if p_val < alpha:
                # Calculate the positions for the significance markers
                x_pos_i = i // 2 - 0.25 + (i % 2) * 0.5
                x_pos_j = j // 2 - 0.25 + (j % 2) * 0.5
                
                # Use the positions in the plot
                #add_significance([x_pos_i, x_pos_j], max_median, height_offset=current_height_offset)

                # Increase the vertical offset for the next line
                current_height_offset += height_offset_increment
   
    plt.tight_layout()
    plt.legend(bbox_to_anchor=(1.25,1),title='Condition', loc = 'upper right',borderaxespad = 0)
    plt.show()

def bar_plot_PSD_ratio_matplotlib(spects_list, conditions, labels, subject_name, colors=None):
    """
    Similar to function above, but uses matplotlib instead of seagen to generate plots (better for plot generation)
    Plot Median PSD Ratios under different conditions for a given subject.

    Parameters:
    spects_list (list of numpy.ndarray): A list containing 3D arrays for different conditions.
    labels (list of str): Labels corresponding to each condition.
    colors (list of str): Colors for each condition.
    subject_name (str): The name of the subject.

    Returns:
    None: The function will plot the median PSD ratios.
    """

    all_data = []
    all_data_labels = []
    data_dict = {'Before': {},
                'During': {},
                'After': {}}

    for spects, label in zip(spects_list, labels):
        before_ratio = (spects[:, :, 0:9].mean(-1)).mean(-1)
        during_ratio = (spects[:, :, 11:27].mean(-1)).mean(-1)   
        after_ratio = (spects[:, :, 29:44].mean(-1)).mean(-1) 
        temp_add = []
        #Only store conditions specified in the input vector "conditions"
        if 'Before' in conditions:
            temp_add.extend([before_ratio])
            data_dict['Before'][label] = before_ratio
            all_data_labels.extend(['Before ' + str(label)])
        if 'During' in conditions:
            temp_add.extend([during_ratio])
            data_dict['During'][label] = during_ratio
            all_data_labels.extend(['During ' + str(label)])
        if 'After' in conditions:
            temp_add.extend([after_ratio])
            data_dict['After'][label] = after_ratio
            all_data_labels.extend(['After ' + str(label)])
        #Add conditions to all_data dict 
        all_data.extend(temp_add)        

    # Finding mean and error
    data_dict_error = {'Before': {},
                        'During': {},
                        'After': {}}
    data_dict_mean = {'Before': {}, 
                        'During': {},
                        'After': {}}
    for time_period in conditions:
        for condition in data_dict[time_period]:
            # Median 
            med_temp = np.median(data_dict[time_period][condition])
            data_dict_mean[time_period][condition] = med_temp

            # 95% confidence interval
            data_temp = (data_dict[time_period][condition],)
            err = st.bootstrap(data_temp,statistic = np.median,confidence_level=0.95, method='percentile' )
            data_dict_error[time_period][condition] = [abs(err.confidence_interval[0]- med_temp),abs(err.confidence_interval[1]- med_temp)]

    # Reorganizing data
    conds = []
    values = []

    # Find mean
    for cond, values_dict in data_dict_mean.items():
        conds.append(cond)
        values.extend(list(values_dict.values()))

    # Find error
    values_error = []
    for cond, values_dict in data_dict_error.items():
        values_error.extend(list(values_dict.values()))

    values_error = np.array(values_error).T.tolist()
    # Define bar y position start and shift values
    plot_floor = 1
    values = [x - plot_floor for x in values]

    # For 2 time conditions (e.g. before and after)
    if len(conditions) == 2:
        # Define bar x positions for bars
        num_conds = len(conditions)
        x1 = range(int(len(values)/num_conds))
        x2 = range(x1[-1]+2,x1[-1]+2 + int(len(values)/num_conds))

        # Plot conditions
        plt.figure(figsize=(5, 3))

        # separate conditinos 
        separation_index = int(len(values)/2)

        plt.bar(x1, values[0:separation_index], bottom = plot_floor, align='center', alpha=0.7,color = colors,yerr = (values_error[0][0:separation_index],values_error[1][0:separation_index]),capsize = 5)
        plt.bar(x2, values[separation_index:int(len(values))], bottom = plot_floor, align='center', alpha=0.7,color = colors,yerr = (values_error[0][separation_index:int(len(values))],values_error[1][separation_index:int(len(values))]),capsize = 5)
    elif len(conditions) == 3:
        # Define bar x positions for bars
        num_conds= len(conditions)
        x1 = range(int(len(values)/num_conds))
        x2 = range(x1[-1]+2,x1[-1]+2 + int(len(values)/num_conds))
        x3 = range(x2[-1]+2,x2[-1]+2 + int(len(values)/num_conds))

        # Plot conditions
        plt.figure(figsize=(5, 3))

        # separate conditinos 
        separation_index = int(len(values)/3)

        plt.bar(x1, values[0:separation_index], bottom = plot_floor, align='center', alpha=0.7,color = colors,yerr = (values_error[0][0:separation_index],values_error[1][0:separation_index]),capsize = 5)
        plt.bar(x2, values[separation_index:separation_index*2], bottom = plot_floor, align='center', alpha=0.7,color = colors,yerr = (values_error[0][separation_index:separation_index*2],values_error[1][separation_index:separation_index*2]),capsize = 5)
        plt.bar(x3, values[separation_index*2:separation_index*3], bottom = plot_floor, align='center', alpha=0.7,color = colors,yerr = (values_error[0][separation_index*2:separation_index*3],values_error[1][separation_index*2:separation_index*3]),capsize = 5)


    # Change format of plot
    #plt.yscale('log')
    plt.title(f'Subject {subject_name}: Median PSD Ratios under Different Conditions')
    plt.ylabel('Median PSD Ratio Value')

    # Add legend and condition titles
    if len(labels) == 2:
        custom_lines = [Line2D([0], [0], color=colors[0], lw=4),
                        Line2D([0], [0], color=colors[1], lw=4)]
        if len(conditions) == 2:
            plt.xticks([0.5,3.5], conditions)
        elif len(conditions) == 3:
            plt.xticks([0.5, 3.5,6.5], conditions)
    else: 
        custom_lines = [Line2D([0], [0], color=colors[0], lw=4),
                        Line2D([0], [0], color=colors[1], lw=4),
                        Line2D([0], [0], color=colors[2], lw=4)]
        if len(conditions) == 2:
            plt.xticks([1,5], conditions)
        elif len(conditions) == 3:
            plt.xticks([1,5,9], conditions)

    plt.legend(custom_lines, labels,loc = 'upper right')
    plt.tight_layout()

    # Calculate the new Bonferroni correction based on the number of comparisons
    num_groups = len(all_data)
    alpha = 0.05 / comb(num_groups, 2)  # Choose 2
    print("alpha: " + str(alpha))
    print(' ')
    for i in range(len(all_data)):
        for j in range(i+1, len(all_data)):
            # Print conditions being compared
            print(all_data_labels[i] + ' and ' + all_data_labels[j])

            # Find p_val
            _, p_val = mannwhitneyu(all_data[i], all_data[j])
            # Pritn pval
            print(p_val<alpha)
            print(p_val)
            print(' ')

    return

def plot_lfp_by_pulses(H_cleaned, stim_start_index, stim_stop_index, pulses):
    if isinstance(pulses, int):
        pulses = [pulses]
    for pulse in pulses:
        plot_lfp_after_removal(H_cleaned[pulse, :, :].T, stim_start_index, stim_stop_index)
    return

def plot_lfp_avg_pulse(H_cleaned, stim_start_index, stim_stop_index):
    avg_pulse = H_cleaned.mean(0)
    plot_lfp_after_removal(avg_pulse.T, stim_start_index, stim_stop_index)
    return

def plot_spectrograms_by_chs(H_cleaned, stim_start_index, stim_stop_index, chs, fs=1000, normalize=False,
                             time_window_duration=0.05, time_halfbandwidth_product=2, n_fft=128, block_out_transitions=False):
    if isinstance(chs, int):
        chs = [chs]
    for ch in chs:
        ch_lfps = H_cleaned[:, ch, :]
        plot_multitaper_spectrogram(ch_lfps, stim_start_index, stim_stop_index, fs, normalize,
                                    time_window_duration, time_halfbandwidth_product, n_fft, block_out_transitions)
    return

def plot_lfp_after_removal(H_cleaned, stim_start_index, stim_stop_index):
    plt.plot(H_cleaned)
    plt.axvline(stim_start_index, color='k', linestyle='--')
    plt.axvline(stim_stop_index, color='k', linestyle='--')
    plt.text(stim_start_index - 501 + 320, H_cleaned.min(), "stim on")
    plt.text(stim_stop_index - 501 + 320, H_cleaned.min(), "stim off")
    plt.xlabel("Time (ms)")
    plt.ylabel("LFP")
    plt.title("Sample neural activity after artifact removal")


def plot_multitaper_spectrogram(ch_lfps, stim_start_index, stim_stop_index, fs=1000, normalize=False,
                                time_window_duration=0.1, time_halfbandwidth_product=2, n_fft=256,
                                block_out_transitions=False, want_data=False, savepath=None, want_fig=False, zrange=None):
    """
    Plots a multitaper spectrogram using given parameters.

    Args:
        ch_lfps: The array of cleaned signals. Averages if given more than 1 signal
        stim_start_index: The start index of the stimulation period.
        stim_stop_index: The end index of the stimulation period.
        fs: The sampling frequency of the data. Default is 1000.
        normalize: Whether to normalize the spectrogram. Default is False.
        time_window_duration: The duration of the time window for the multitaper method (seconds). Default is 0.1.
        time_halfbandwidth_product: The product of time and half bandwidth for the multitaper method. Default is 2.
        n_fft: The length of the FFT used in the multitaper method. Default is 256.
    """
    # Create a Multitaper instance
    m = Multitaper(time_series=ch_lfps.T,
                   sampling_frequency=fs,
                   time_halfbandwidth_product=time_halfbandwidth_product,
                   time_window_duration=time_window_duration,
                   time_window_step=time_window_duration,
                   n_fft_samples=n_fft)
    # Create a Connectivity instance from Multitaper instance
    c = Connectivity.from_multitaper(m)
    tf = c.power()
    tf = np.swapaxes(tf, 0, 2)

    # Frequency range to consider
    # NOTE CONSIDER REPLACING THIS WITH A INDEX LIST SEARCH
    tf = tf[:, :int(tf.shape[1]*2/5), :] # This line manually linits the frequency range to 1 to 2/5 of total range aka 1:200Hz (originially 1:500Hz)
    freqs = m.frequencies[:int(m.frequencies.size / 2)]

    # If normalization is required
    if normalize:
        # Get tf before stim starts
        before_stim_tf = tf[:, :, :int(stim_start_index/time_window_duration/fs)]

        # Normalize all tfs by the mean of the tf before stim starts
        tf = tf / before_stim_tf.mean(2)[:, :, None]

        if block_out_transitions:
            tf[:, :, int(stim_start_index/time_window_duration/fs):int(stim_start_index/time_window_duration/fs)+1] = np.nan
            tf[:, :, int(stim_stop_index/time_window_duration/fs):int(stim_stop_index/time_window_duration/fs)+1] = np.nan

        if want_data: # note that log transform does not happen if return data
            return tf

        if zrange:
            fig = go.Figure(data=go.Heatmap(z=10*np.log10(tf.mean(0)),
                                            colorscale=px.colors.diverging.RdBu_r,
                                            zmid=0,
                                            zmin=-zrange,
                                            zmax=zrange,
                                            ))
        else:
            fig = go.Figure(data=go.Heatmap(z=10*np.log10(tf.mean(0)),
                                        colorscale=px.colors.diverging.RdBu_r,
                                        zmid=0))

    else:
        if block_out_transitions:
            tf[:, :, int(stim_start_index/time_window_duration/fs):int(stim_start_index/time_window_duration/fs)+1] = np.nan
            tf[:, :, int(stim_stop_index/time_window_duration/fs):int(stim_stop_index/time_window_duration/fs)+1] = np.nan

        if want_data:
            return tf

        # Create a figure and plot the data
        fig = go.Figure(data=go.Heatmap(z=10*np.log10((tf.mean(0))),
                                        colorscale=px.colors.sequential.Jet))

    # Configure y-axes
    fig.update_yaxes(autorange=True)
    fig.update_layout(yaxis=dict(
        tickmode='array',
        tickvals=np.linspace(0, tf.shape[1]-1, 11),
        ticktext=np.linspace(0, 200, 11),
    ))

    # Configure x-axes
    fig.update_layout(xaxis=dict(
        tickmode='array',
        tickvals=np.linspace(0, tf.shape[2], int(ch_lfps.shape[1]/200+1)),
        ticktext=np.linspace(0, ch_lfps.shape[1], int(ch_lfps.shape[1]/200+1)),
    ))

    # Configure layout
    fig.update_layout(
        title=str(int(time_window_duration*1000))+"ms multitaper w/ "+str(int(time_halfbandwidth_product*2+1))+" tapers, no overlap",
        xaxis_title="Time (ms)",
        yaxis_title="Freq (Hz)",
        legend_title="dB",
    )
    fig.add_vline(x=stim_start_index / time_window_duration / fs - .5)
    fig.add_vline(x=stim_stop_index / time_window_duration / fs - .5)

    # Save the figure
    if savepath is not None:
        fig.write_image(savepath)

    if want_fig:
        return fig

    # Show the figure
    fig.show()
    return

def plot_spect_w_sigs(tf, fig, bon_f_pval):
    # get first 500 ms of data
    before_tf = tf[:, :, :10] # now in shape (pulses, freqs, time)
    # combine the time and pulses axes
    # Transpose to bring the first and third axes together
    before_tf = before_tf.swapaxes(1, 2) # now in shape (pulses, time, freqs)
    # Now we can reshape, combining the first and second axes
    before_tf = before_tf.reshape(-1, before_tf.shape[2]) # now in shape (pulses*time, freqs)

    ps = []
    stats_mark = []
    # loop over the rest of the tf
    for freq_i in range(tf.shape[1]):
        for time_j in range(tf.shape[2]):
            if np.isnan(tf[:, freq_i, time_j]).max():
                continue

            # get the data
            tf_block = tf[:, freq_i, time_j] # in shape (pulses)

            # do stats to compare to the baseline
            p = stats.ttest_ind(tf_block, before_tf[:, freq_i])[1]
            ps.append(p)

            # are these values higher or lower than baselien
            if np.mean(tf_block) > np.mean(before_tf[:, freq_i]):
                stats_mark.append(1) # Increase
            else: 
                stats_mark.append(0) # Decrease

    bon_f_pval = 0.005
    print(bon_f_pval)
    xs_up = []
    ys_up = []
    xs_down = []
    ys_down = []
    counter = 0
    for freq_i in range(tf.shape[1]):
        for time_j in range(tf.shape[2]):
            if np.isnan(tf[:, freq_i, time_j]).max():
                continue
            if ps[counter] < bon_f_pval:
                if stats_mark[counter] ==1:
                    xs_up.append(time_j)
                    ys_up.append(freq_i)
                elif stats_mark[counter] == 0:
                    xs_down.append(time_j)
                    ys_down.append(freq_i)
            counter += 1

    scatter_up = go.Scatter(
        x=xs_up,
        y=ys_up,
        mode='markers',
        marker=dict(
            size=5,
            color='black',
            symbol=5
        ),
    )

    scatter_down = go.Scatter(
        x=xs_down,
        y=ys_down,
        mode='markers',
        marker=dict(
            size=5,
            color='black',
            symbol=6
        ),
    )

    fig.add_trace(scatter_up)
    fig.add_trace(scatter_down)

    # change the xmin and xmax
    fig.update_layout(xaxis=dict(
        range=[0-.5, 45+.5],
        constrain='domain'
    ))
    fig.update_layout(yaxis=dict(
        range=[0-.5, 24+.5],
        constrain='domain'
    ))

    # Configure y-axes
    fig.update_layout(yaxis=dict(
        tickmode='array',
        tickvals=np.linspace(0, 24, 11),
        ticktext=np.linspace(0, 200, 11),
    ))

    # Configure x-axes
    fig.update_layout(xaxis=dict(
        tickmode='array',
        tickvals=np.linspace(0, 45, 24),
        ticktext=np.linspace(0, 2300, 24),
    ))

    # Configure layout
    fig.update_layout(
        xaxis_title="Time (ms)",
        yaxis_title="Freq (Hz)",
        legend_title="dB",
    )
    fig.add_vline(x=501 / .05 / 1000, line_width=10)
    fig.add_vline(x=1401 / .05 / 1000, line_width=10)
    return fig

def plot_multitaper_spectrogram_ratio(ch_lfps_stim, ch_lfps_nostim, stim_start_index, stim_stop_index, fs=1000,
                                      time_window_duration=0.05, time_halfbandwidth_product=2, n_fft=128,
                                      block_out_transitions=True, savepath=None, want_fig=False, log_scale=True,want_data = False):
    # Plots a spectrogram of the stim condition ratio to the non stim condition
    # ch_lfps_stim: The array of cleaned signals for the stim condition. Just one channel.
    # ch_lfps_nostim: The array of cleaned signals for the non stim condition. Just one channel.
    # stim_start_index: The start index of the stimulation period.
    # stim_stop_index: The end index of the stimulation period.
    # fs: The sampling frequency of the data. Default is 1000.
    # time_window_duration: The duration of the time window for the multitaper method (seconds). Default is 0.1.
    # time_halfbandwidth_product: The product of time and half bandwidth for the multitaper method. Default is 2.
    # n_fft: The number of points to use for the FFT. Default is 256.
    # block_out_transitions: Whether to block out the transitions between trials. Default is False.

    # Create Multitaper instances for both stim and nostim conditions
    m_stim = Multitaper(time_series=ch_lfps_stim.T,
                        sampling_frequency=fs,
                        time_halfbandwidth_product=time_halfbandwidth_product,
                        time_window_duration=time_window_duration,
                        time_window_step=time_window_duration,
                        n_fft_samples=n_fft)
    # Create a Connectivity instance from Multitaper instance
    c_stim = Connectivity.from_multitaper(m_stim)
    tf_stim = c_stim.power()
    tf_stim = np.swapaxes(tf_stim, 0, 2).mean(0)

    m_nostim = Multitaper(time_series=ch_lfps_nostim.T,
                          sampling_frequency=fs,
                          time_halfbandwidth_product=time_halfbandwidth_product,
                          time_window_duration=time_window_duration,
                          time_window_step=time_window_duration,
                          n_fft_samples=n_fft)
    # Create a Connectivity instance from Multitaper instance
    c_nostim = Connectivity.from_multitaper(m_nostim)
    tf_nostim = c_nostim.power()
    tf_nostim = np.swapaxes(tf_nostim, 0, 2).mean(0)

    # Calculate the ratio of the stim to the nostim condition
    tf_ratio = tf_stim / tf_nostim

    # Frequency range to consider
    tf_ratio = tf_ratio[:int(tf_ratio.shape[1-1]*2/5), :]
    freqs = m_stim.frequencies[:int(m_stim.frequencies.size / 2)]

    if block_out_transitions:
        tf_ratio[:, int(stim_start_index/time_window_duration/fs):int(stim_start_index/time_window_duration/fs)+1] = np.nan
        tf_ratio[:, int(stim_stop_index/time_window_duration/fs):int(stim_stop_index/time_window_duration/fs)+1] = np.nan
    if want_data:
            return tf_ratio
    
    if log_scale:
        zmid=0
        tf_ratio = np.log10(tf_ratio)
    else:
        zmid=1

    # Create a figure and plot the data
    fig = go.Figure(data=go.Heatmap(z=tf_ratio,
                                    colorscale=px.colors.diverging.RdBu_r,
                                    zmid=zmid))

    # Configure y-axes
    fig.update_yaxes(autorange=True)
    fig.update_layout(yaxis=dict(
        tickmode='array',
        tickvals=np.linspace(0, tf_ratio.shape[1-1]-1, 11),
        ticktext=np.linspace(0, 200, 11),
    ))

    # Configure x-axes
    fig.update_layout(xaxis=dict(
        tickmode='array',
        tickvals=np.linspace(0, tf_ratio.shape[1], int(ch_lfps_stim.shape[-1]/200+1)),
        ticktext=np.linspace(0, ch_lfps_stim.shape[-1], int(ch_lfps_stim.shape[-1]/200+1)),
    ))

    # Configure layout
    fig.update_layout(
        title=str(int(time_window_duration*1000))+"ms multitaper w/ "+str(int(time_halfbandwidth_product*2+1))+" tapers, no overlap",
        xaxis_title="Time (ms)",
        yaxis_title="Freq (Hz)",
        legend_title="dB",
    )
    fig.add_vline(x=stim_start_index / time_window_duration / fs - .5)
    fig.add_vline(x=stim_stop_index / time_window_duration / fs - .5)

    if want_fig:
        return fig

    # Show the figure

    if savepath:
        # save figure as pdf
        fig.write_image(savepath)

def plot_epoch_psds(lfp, delay=100, fs=1000, n_fft=256, n_per_seg=200, time_halfbandwidth_product=2.5, time_window_duration=.4,
                    time_window_step=.1, save=False, save_path=None):
    """
    Function to plot power spectral density (PSD) for different epochs.

    Parameters
    ----------
    lfp : np.ndarray
        Array of Local Field Potential (LFP) data. The shape should be (n_pulses, n_chs, n_samples).
    delay : int, optional
        Delay in number of samples to account for stimulus onset/offset, by default 100.
    fs : int, optional
        The sampling frequency of the LFP data, by default 1000.
    n_fft : int, optional
        Length of the FFT used, by default 256.
    n_per_seg : int, optional
        Length of each segment, by default 200.
    time_halfbandwidth_product : float, optional
        Time half bandwidth product used in multitaper method, by default 2.5.
    time_window_duration : float, optional
        Duration of time window for short-time Fourier transform, by default 0.4.
    time_window_step : float, optional
        Step size for advancing the time window in short-time Fourier transform, by default 0.1.
    save : bool, optional
        Whether to save the plot, by default False.
    save_path : str, optional
        Path to save the plot, by default None.

    Returns
    -------
    None
        The function creates and displays a matplotlib plot.
    """

    # Divide LFP data into three epochs based on stimulation
    before_stim_for_psds = lfp[:, :, :500]
    during_stim_for_psds = lfp[:, :, 501+delay:1400]
    after_stim_for_psds = lfp[:, :, 1401+delay:]

    all_psds = []

    for epoch in [before_stim_for_psds, during_stim_for_psds, after_stim_for_psds]:
        # Change epoch shape from (n_pulses, n_chs, n_samples) to (n_chs, n_pulses, n_samples)
        epoch = np.swapaxes(epoch, 0, 1)

        s_tf = compute_tf(epoch, method='kramer_mtpr', upper_freq=200, fs=fs, n_jobs=1, output='power', n_per_seg=n_per_seg, n_fft=n_fft, minlen=10, time_halfbandwidth_product=time_halfbandwidth_product, time_window_duration=time_window_duration, time_window_step=time_window_step)
        all_psds.append(s_tf[0])

    # Calculate the average PSD for each channel during the "before_stim_for_psds" period
    average_before_stim_psd_per_ch = all_psds[0].mean(-1)

    # Define the list of epochs and their labels
    epochs = ['Before', 'During', 'After']

    # Define the channels to be plotted
    chs = range(all_psds[0].shape[0])

    # Define the number of epochs
    n_epochs = len(all_psds)

    fig, axs = plt.subplots(n_epochs, 2, figsize=(10, 5 * n_epochs), sharey='col')

    # Iterate over the different epochs
    for i, psd in enumerate(all_psds):
        # Find the frequencies less than or equal to 200Hz
        mask = s_tf[1] <= 200

        for ch in chs:
            # Plot the PSD for the current channel and epoch
            axs[i, 0].plot(s_tf[1][mask], np.log10(psd[ch].mean(-1)[mask]), label=f'Channel {ch}')

            # Calculate the ratio of the current PSD to the average "before_stim_for_psds" PSD for the same channel
            ratio = psd[ch].mean(-1)[mask] / average_before_stim_psd_per_ch[ch][mask]

            # Plot the ratio for the current channel and epoch
            axs[i, 1].plot(s_tf[1][mask], ratio, label=f'Channel {ch}')
            # axs[i, 1].set_yscale('log')

        # Add labels and a legend to the PSD plot
        axs[i, 0].set_title(f'{epochs[i]} stimulation PSD')
        axs[i, 0].set_xlabel('Frequency (Hz)')
        axs[i, 0].set_ylabel('Power Spectral Density (dB)')
#         axs[i, 0].legend()

        # Add labels and a legend to the ratio plot
        axs[i, 1].set_title(f'{epochs[i]} stimulation PSD / before stimulation PSD')
        axs[i, 1].set_xlabel('Frequency (Hz)')
        axs[i, 1].set_ylabel('Ratio')
#         axs[i, 1].legend()
    axs[0, 1].legend()

    # Save the figure if specified
    if save:
        plt.savefig(save_path)

    # Show the plots
    plt.show()


def plot_stim_nostim_psds_from_dict(lfp_dict, delay=100, fs=1000, n_fft=256, n_per_seg=200, time_halfbandwidth_product=2.5,
                                    time_window_duration=.4, time_window_step=.1, average_over_channels=False, save=False,
                                    save_path=None, ylims=None, log=True, want_results=False, all_results=False):
    """
    Function to calculate and plot the Power Spectral Density (PSD) between stimulation and no-stimulation trials.

    Arguments:
    lfp_dict : dictionary
        Dictionary containing local field potential (LFP) data. Should have 'stim' and 'nostim' keys.
    delay : int, optional
        Delay in milliseconds to take into account in the computation (default is 100).
    fs : int, optional
        Sampling frequency (default is 1000).
    n_fft : int, optional
        Length of the FFT used in the computation (default is 256).
    n_per_seg : int, optional
        Length of each segment (default is 200).
    time_halfbandwidth_product : float, optional
        Time-half bandwidth product for multitaper method (default is 2.5).
    time_window_duration : float, optional
        Duration of the moving time window (default is 0.4).
    time_window_step : float, optional
        Step size of the moving time window (default is 0.1).
    average_over_channels : boolean, optional
        If True, averages PSD over channels (default is False).
    save : boolean, optional
        If True, saves the plot (default is False).
    save_path : str, optional
        Path to save the plot (default is None).
    ylims : tuple, optional
        Y-axis limits for the plots (default is None).

    Returns:
    fig : figure object
        The plot figure.
    stim_psd_lists : list
        List of PSDs for 'stim' periods.
    nostim_psd_lists : list
        List of PSDs for 'nostim' periods.
    freqs : list
        List of frequencies used in the calculation.
    """

    fig, axs = plt.subplots(1, 2, figsize=(10, 3), sharey=True)

    stim_psd_lists_during = []
    nostim_psd_lists_during = []
    stim_psd_lists_after = []
    nostim_psd_lists_after = []
    freqs = None

    for date in lfp_dict.keys():
        for period, stim_list, nostim_list in zip(['during', 'after'], [stim_psd_lists_during, stim_psd_lists_after], [nostim_psd_lists_during, nostim_psd_lists_after]):

            # Define the stimulus types
            stim_types = ['stim', 'nostim']

            # Initialize the list to store the results
            stim_info = []
            nostim_info = []

            # Loop over the stimulus types
            for stimtype in stim_types:
                # Define the time slice to analyze
                if period == 'during':
                    time_slice = slice(501+delay, 1400)
                elif period == 'after':
                    time_slice = slice(1401+delay, lfp_dict[date][stimtype].shape[2])

                # Extract the relevant data
                data = lfp_dict[date][stimtype][:, :, time_slice]

                # Rearrange the axes of the data
                data = np.swapaxes(data, 0, 1)

                tf = compute_tf(
                    data,
                    method='kramer_mtpr',
                    upper_freq=200,
                    fs=fs,
                    n_jobs=1,
                    output='power',
                    n_per_seg=n_per_seg,
                    n_fft=n_fft,
                    minlen=10,
                    time_halfbandwidth_product=time_halfbandwidth_product,
                    time_window_duration=time_window_duration,
                    time_window_step=time_window_step,
                    expectation_type='tapers')

                # Call the function and append the result to the appropriate list
                if stimtype == 'stim':
                    stim_info = tf
                else:
                    nostim_info = tf

            stim_psd, stim_freq = stim_info # stim_psd is in shape (trials, channels, freqs, time)
            stim_psd = np.mean(stim_psd, 3) # average over time; now in shape (trials, channels, freqs)
            nostim_psd, nostim_freq = nostim_info
            nostim_psd = np.mean(nostim_psd, 3)

            if average_over_channels:
                stim_list.append(np.median(stim_psd, 0))
                nostim_list.append(np.median(nostim_psd, 0))
            else:
                stim_list.append(stim_psd)
                nostim_list.append(nostim_psd)

            if freqs is None:
                freqs = stim_freq

    if want_results and all_results:
        result_stim_psd_lists_during = np.vstack([sub_array.reshape(-1, sub_array.shape[-1]) for sub_array in stim_psd_lists_during])
        result_nostim_psd_lists_during = np.vstack([sub_array.reshape(-1, sub_array.shape[-1]) for sub_array in nostim_psd_lists_during])
        result_stim_psd_lists_after = np.vstack([sub_array.reshape(-1, sub_array.shape[-1]) for sub_array in stim_psd_lists_after])
        result_nostim_psd_lists_after = np.vstack([sub_array.reshape(-1, sub_array.shape[-1]) for sub_array in nostim_psd_lists_after])

    stim_psd_lists_during = np.vstack([np.median(sub_array, 0) for sub_array in stim_psd_lists_during]) # take the median over trials for each channel
    nostim_psd_lists_during = np.vstack([np.median(sub_array, 0) for sub_array in nostim_psd_lists_during]) # and combine sessions
    stim_psd_lists_after = np.vstack([np.median(sub_array, 0) for sub_array in stim_psd_lists_after]) # yielding shape (channels, freqs)
    nostim_psd_lists_after = np.vstack([np.median(sub_array, 0) for sub_array in nostim_psd_lists_after])

    idx_200Hz = np.where(freqs <= 200)[0][-1]

    for period, stim_psd_list, nostim_psd_list, ax in zip(['During Stim', 'After Stim'], [stim_psd_lists_during, stim_psd_lists_after], [nostim_psd_lists_during, nostim_psd_lists_after], axs):
        for stim_psd, nostim_psd in zip(stim_psd_list, nostim_psd_list):
            ratio = stim_psd / nostim_psd
            ax.plot(freqs[:idx_200Hz], ratio[:idx_200Hz], color='gray', alpha=0.3)

        ax.plot(freqs[:idx_200Hz], (np.mean(stim_psd_list, 0) / np.mean(nostim_psd_list, 0))[:idx_200Hz], color='blue', label='Ratio of averages')
        print("plotting ratios of average not average ratios")
        ax.set_title(period)
        ax.set_xlabel('Frequency (Hz)')
        ax.set_ylabel('Power Spectral Density Ratio')

        if log:
            ax.set_yscale('log')

        if ylims is not None:
            ax.set_ylim(ylims)

        ax.legend()

    if save:
        plt.savefig(save_path)

    if want_results:
        if all_results:
            return fig, result_stim_psd_lists_during[:, :idx_200Hz], result_nostim_psd_lists_during[:, :idx_200Hz], result_stim_psd_lists_after[:, :idx_200Hz], result_nostim_psd_lists_after[:, :idx_200Hz], freqs[:idx_200Hz]
        else:
            return fig, stim_psd_lists_during[:, :idx_200Hz], nostim_psd_lists_during[:, :idx_200Hz], stim_psd_lists_after[:, :idx_200Hz], nostim_psd_lists_after[:, :idx_200Hz], freqs[:idx_200Hz]
    plt.show()



def plot_epoch_psds_multi(lfp_list, delay=100, fs=1000, n_fft=256, n_per_seg=200, time_halfbandwidth_product=2.5, time_window_duration=.4,
                          time_window_step=.1, save=False, save_path=None):
    """
    Function to plot power spectral density (PSD) for different epochs for multiple LFP data arrays.

    Parameters
    ----------
    lfp_list : list of np.ndarray
        List of arrays of Local Field Potential (LFP) data. Each array shape should be (n_pulses, n_chs, n_samples).
    Other parameters are same as in the function `plot_epoch_psds`.

    Returns
    -------
    None
        The function creates and displays a matplotlib plot.
    """

    # Initialize a list to store all psd data for averaging later
    all_psds_list = [[], [], []]
    all_ratios_list = [[], [], []]

    fig, axs = plt.subplots(3, 2, figsize=(10, 5 * 3), sharey='col')

    for lfp in lfp_list:

        # Divide LFP data into three epochs based on stimulation
        before_stim_for_psds = lfp[:, :, :500]
        during_stim_for_psds = lfp[:, :, 501+delay:1400]
        after_stim_for_psds = lfp[:, :, 1401+delay:]

        all_psds = []

        for epoch in [before_stim_for_psds, during_stim_for_psds, after_stim_for_psds]:
            # Change epoch shape from (n_pulses, n_chs, n_samples) to (n_chs, n_pulses, n_samples)
            epoch = np.swapaxes(epoch, 0, 1)

            s_tf = compute_tf(epoch, method='kramer_mtpr', upper_freq=200, fs=fs, n_jobs=1, output='power', n_per_seg=n_per_seg, n_fft=n_fft, minlen=10, time_halfbandwidth_product=time_halfbandwidth_product, time_window_duration=time_window_duration, time_window_step=time_window_step)
            all_psds.append(s_tf[0])

        # Calculate the average PSD for each channel during the "before_stim_for_psds" period
        average_before_stim_psd_per_ch = np.median(all_psds[0], -1)

        # Define the list of epochs and their labels
        epochs = ['Before', 'During', 'After']

        # Define the channels to be plotted
        chs = range(all_psds[0].shape[0])

        # Define the number of epochs
        n_epochs = len(all_psds)


        # Iterate over the different epochs
        for i, psd in enumerate(all_psds):
            # Find the frequencies less than or equal to 200Hz
            mask = s_tf[1] <= 200

            for ch in chs:
                # Plot the PSD for the current channel and epoch
                axs[i, 0].plot(s_tf[1][mask], np.log10(np.median(psd[ch], -1)[mask]), label=f'Channel {ch}', color='gray', alpha=.3)
                all_psds_list[i].append(np.log10(np.median(psd[ch], -1)[mask]))

                # Calculate the ratio of the current PSD to the average "before_stim_for_psds" PSD for the same channel
                ratio = np.median(psd[ch], -1)[mask] / average_before_stim_psd_per_ch[ch][mask]

                all_ratios_list[i].append(ratio)

                # Plot the ratio for the current channel and epoch
                axs[i, 1].plot(s_tf[1][mask], ratio, label=f'Channel {ch}', color='gray', alpha=.3)
                # axs[i, 1].set_yscale('log')

            # Add labels and a legend to the PSD plot
            axs[i, 0].set_title(f'{epochs[i]} stimulation PSD')
            axs[i, 0].set_xlabel('Frequency (Hz)')
            axs[i, 0].set_ylabel('Power Spectral Density (dB)')
            #         axs[i, 0].legend()

            # Add labels and a legend to the ratio plot
            axs[i, 1].set_title(f'{epochs[i]} stimulation PSD / before stimulation PSD')
            axs[i, 1].set_xlabel('Frequency (Hz)')
            axs[i, 1].set_ylabel('Ratio')
        #         axs[i, 1].legend()

    for i in range(3):
        all_psds_list[i] = np.array(all_psds_list[i])
        all_ratios_list[i] = np.array(all_ratios_list[i])

        # plot the average values in blue
        axs[i, 0].plot(s_tf[1][mask], np.median(all_psds_list[i], 0), color='blue', alpha=1)
        axs[i, 1].plot(s_tf[1][mask], np.median(all_ratios_list[i], 0), color='blue', alpha=1)

    plt.show()

    # axs[0, 1].legend()
