import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy import stats
from scipy.signal import savgol_filter


def get_data_around_stim(stim_data, rec_data, stim_threshold, before_ms,
                         after_ms, stim_channel=4,manual_trial_length = 0):
    """
    This function isolates some neural data before stimulation, during stimulation, and after stimulation.
    
    Parameters:
    stim_data (np.array): Array containing stimulation data. Shape is (n, x).
    rec_data (np.array): Array containing recorded data. Shape is (m, t).curr_reaction_time_x
    stim_threshold (int or float): The threshold to determine the start and end of stimulation.
    
    Returns:
    np.array: Array containing isolated data with shape (s, m, t), where s is the number of stimulations, m is the number of channels, and t is the time duration.
    """
    # Calculate the difference between consecutive elements in `stim_data` along the first axis

    yhat = savgol_filter(stim_data[:,stim_channel-1], 51, 3) # window size 51, polynomial order 3
    new_y_hat = []
    for i in yhat - np.mean(yhat):
        if i > 1:
            new_y_hat.append(10)
        else:
            new_y_hat.append(0)
    stim_diff = np.diff(new_y_hat)
    # Find the indices of elements in `stim_diff` that are greater than `stim_threshold`
    stim_start = np.where(stim_diff > stim_threshold)[0]
    # Find the indices of elements in `stim_diff` that are less than -`stim_threshold`
    stim_end = np.where(stim_diff < -stim_threshold)[0]
    # Create an empty list to store the isolated data
    stim_surr_datas = []
    # Loop through each stimulation event
    for stim_i in range(len(stim_start)):
        # Get the start and end indices of the current stimulation event
        start = stim_start[stim_i] + 1
        end = stim_end[stim_i] + 1
        # Skip the current stimulation event if the start index is less than before_ms
        if start < before_ms:
            continue
        # Get the data for the current stimulation event and its surroundings
        if manual_trial_length != 0:
            stim_surr_data = rec_data[:, start - before_ms:start+manual_trial_length + after_ms]
        else:
            stim_surr_data = rec_data[:, start - before_ms:end + after_ms]
        # check that its the same size as the previous
        if len(stim_surr_datas) > 0:
            if stim_surr_datas[-1].shape != stim_surr_data.shape:
                # skip it if not
                print("Data size around this pulse is not the same as last pulse; skipping")
                print("past: " + str(stim_surr_datas[-1].shape ) + ", curr " + str(stim_surr_data.shape))
                continue
        # Append the isolated data to the list
        stim_surr_datas.append(stim_surr_data)
#         print(stim_surr_data.shape) # for debugging; remove
    # Stack the list of isolated data into a single array
    stim_surr_datas = np.stack(stim_surr_datas)
    # Print the shape of the resulting array
    print("Shape: stim, channel, time, is: " +
          str(stim_surr_datas.shape))  # stim, channel, time
    # Return the isolated data
    return stim_surr_datas

def get_data_around_stim_baseline(rec_data, before_ms = 500, after_ms = 900 , trial_length = 900, number_of_trials = 2):
    """
    This function isolates some neural data before stimulation, during stimulation, and after stimulation in a BASELINE recording
    Allows analysis on baseline data similar to stimulated data
    
    Parameters:
    rec_data (np.array): Array containing recorded data. Shape is (m, t).
    before_ms: number of indicies before onset of "stim"
    after_ms: number of indicies after offset of "stim"
    trial_length: Duration from "stim" on and "stim" off
    number_of trials: Number of trials to break the baseline recording down to

    Returns:
    np.array: Array containing isolated data with shape (s, m, t), where s is the number of stimulations, m is the number of channels, and t is the time duration.
    """
    # Define fake stim indicies that are evenly spaced along the basline data
    stim_idx = np.linspace(before_ms*2 +1000,len(rec_data[0])-(after_ms*2),number_of_trials)
    if (stim_idx[1] - stim_idx[0]) < (before_ms + trial_length + after_ms):
        print("Breaking down recording into too many trials! Trials are overlapping")
    # Create an empty list to store the isolated data
    stim_surr_datas = []
    # Loop through each "stim" index
    for idx in stim_idx:
        # Get data from current "stim" event and its surroundings
        stim_surr_data = rec_data[:, int(idx) - before_ms:int(idx) + after_ms + trial_length]
        # Append the isolated data to the list
        stim_surr_datas.append(stim_surr_data)
    # Stack the list of isolated data into a single array
    stim_surr_datas = np.stack(stim_surr_datas)
    # Print the shape of the resulting array
    print("Shape: stim, channel, time, is: " +str(stim_surr_datas.shape))  # stim, channel, time
    return stim_surr_datas


def get_data_around_stim_from_log(stim_data, rec_data, log, start_xipp_time, stim_threshold, before_ms, after_ms,
                                  stim_channel=1, trial_nums='all', cue='end_target_shown', want_trial_nums=False):
    """
    Extracts neural recording data around the time of stimulation, based on both logged cues and an analog signal threshold.

    Args:
    - stim_data (np.array): Array of the stimulation data. Should have a shape (time, channels).
    - rec_data (np.array): Array of the recorded neural data. Should have a shape (channels, time).
    - log (DataFrame): DataFrame of game log data.
    - start_xipp_time (int): Start time of Xippmex in the same time units as the log.
    - stim_threshold (float): Threshold to detect actual stimulation from the analog signal.
    - before_ms (int): Amount of data (in ms) to extract before the detected stimulation.
    - after_ms (int): Amount of data (in ms) to extract after the detected stimulation.
    - stim_channel (int, optional): Channel index (0-indexed) in stim_data which carries the stimulation signal. Defaults to 1.
    - trial_nums (list or 'all', optional): List of trial numbers to consider, or 'all' to consider all trials. Defaults to 'all'.
    - cue (str, optional): Log event that indicates slightly before when the stimulation was supposed to occur. Defaults to 'end_target_shown'.
    - want_trial_nums (bool, optional): Whether to return the list of trial numbers corresponding to the extracted data. Defaults to False.

    Returns:
    - stim_surr_datas (np.array): Array of extracted data with shape (number of stimulations, channels, time around stim).
    - trials_returned (list, optional): List of trial numbers corresponding to stim_surr_datas. Only returned if want_trial_nums is True.
    """

    trials_returned = []

    if trial_nums == 'all':
        trial_nums = log.trial.unique()

    stim_surr_datas = []

    for trial_num in trial_nums:
        # Only consider trials with 'stim' type
        stim_exists = len(log[(log.trial == trial_num) & (log.type == 'stim')]) > 0
        if not stim_exists:
            continue

        trial_log = log[log.trial == trial_num]
        stim_start_time_log = trial_log[trial_log.event == cue].xippmex_time.iloc[0]

        # Check next trial start time
        if trial_num + 1 in trial_nums:
            next_trial_start_time = log[(log.trial == trial_num + 1) & (log.event == 'trialstart')].xippmex_time.iloc[0]
        else:
            next_trial_start_time = len(stim_data) * 30 + start_xipp_time # end of data

        # Convert the start times to indices
        stim_start_ms_index = int((stim_start_time_log - start_xipp_time) / 30)
        next_trial_start_ms_index = int((next_trial_start_time - start_xipp_time) / 30)

        # Within the above range, detect the actual stim start from the analog signal using diff
        window_diff = np.diff(stim_data[stim_start_ms_index:next_trial_start_ms_index, stim_channel-1])
        actual_stim_starts = np.where(window_diff > stim_threshold)[0]

        if len(actual_stim_starts) == 0:
            continue

        actual_stim_start = actual_stim_starts[0] + stim_start_ms_index

        # Extract the data around the actual stim
        stim_surr_data = rec_data[:, actual_stim_start - before_ms:actual_stim_start + after_ms]

        if len(stim_surr_datas) > 0:
            if stim_surr_datas[-1].shape != stim_surr_data.shape:
                print("Data size around this pulse is not the same as last pulse; skipping")
                continue

        stim_surr_datas.append(stim_surr_data)
        trials_returned.append(trial_num)

    # check if empty
    if len(stim_surr_datas) == 0:
        stim_surr_datas = None
        print("No stims found")
    else:
        stim_surr_datas = np.stack(stim_surr_datas)
        print("Shape: stim, channel, time, is: " + str(stim_surr_datas.shape))
    if want_trial_nums:
        return stim_surr_datas, trials_returned
    else:
        return stim_surr_datas


def get_data_around_cue(rec_data, log, start_xipp_time, before_ms, after_ms, trial_nums='all', trial_type='all',
                        cue='end_target_shown', want_trial_nums=False):
    """
    Returns recording data around the time when the tone was sounded for a game trial.

    Args:
        rec_data: The recording data.
        log: The game log.
        start_xipp_time: The start time of Xippmex.
        before_ms: Time in milliseconds before the tone.
        after_ms: Time in milliseconds after the tone.
        trial_nums: The trial numbers to consider. Defaults to [10]. Use 'all' to consider all trials.
        trial_type: The trial type to consider. Defaults to 'all'. Options are 'stim', 'nostim', or 'all'.
        cue: The cue to consider. Defaults to 'end_target_shown'. Options are events in the log.

    Returns:
        tone_datas: List of the data around the go tone for each trial in trial_nums.
    """
    trials_returned = []

    # If 'all' trials are selected
    if trial_nums == 'all':
        trial_nums = log.trial.unique()

    tone_datas = []
    for trial_num in trial_nums:
        # If a specific trial type is selected
        if trial_type != 'all':
            stim_exists = len(log[(log.trial == trial_num) & (log.type == 'stim')]) > 0
            if stim_exists and trial_type == 'nostim':
                continue
            elif not stim_exists and trial_type == 'stim':
                continue
            elif trial_type not in ['stim', 'nostim']:
                raise ValueError('trial_type must be stim or nostim or all')

        trial_log = log[log.trial == trial_num]
        go_tone_time = trial_log[trial_log.event == cue].xippmex_time
        if len(go_tone_time) == 0:
            continue

        # Convert the go_tone_time to the index of the recording data
        go_tone_ms_index = int((go_tone_time - start_xipp_time) / 30)

        # Get the data around the go tone
        tone_data = rec_data[:, go_tone_ms_index - before_ms:go_tone_ms_index + after_ms]

        if tone_data.shape[1] == 0:
            print("No rec data around this pulse; skipping")
            continue

        # check that its the same size as the previous
        if len(tone_datas) > 0:
            if tone_datas[-1].shape != tone_data.shape:
                # skip it if not
                print("Data size around this pulse is not the same as last pulse; skipping")
                continue

        tone_datas.append(tone_data)
        trials_returned.append(trial_num)

    if len(tone_datas) == 0:
        datas_to_return = None
    else:
        datas_to_return = np.stack(tone_datas)

    if want_trial_nums:
        return datas_to_return, trials_returned
    return datas_to_return



import numpy as np
from scipy import stats

def remove_outlier_trials(data, threshold=6):
    """
    Removes trials from a 3D numpy array where any channel's standard deviation,
    after Z-scoring over time, exceeds a certain threshold.

    Parameters:
    data (np.ndarray): 3D numpy array of shape (trials, channels, timestamps).
                       Represents the data for all trials, channels, and timestamps.
    threshold (float): Threshold for Z-scores of standard deviations. Trials are removed
                       if any channel's Z-scored standard deviation exceeds this value.

    Returns:
    np.ndarray: Filtered data.
    np.ndarray: Mask of retained trials.
    """
    # Compute standard deviation for each channel over time
    std_devs = data.std(axis=2)
    # Compute Z-scores
    z_scores = stats.zscore(std_devs, axis=0)
    # Create a boolean mask for trials where no channel crosses the threshold
    mask = np.all(np.abs(z_scores) <= threshold, axis=1)
    # Use the mask to filter out the trials
    data_filtered = data[mask, :, :]
    return data_filtered, mask

def iterative_remove_outlier_trials(data, threshold=6, trialnums=None):
    """
    Iteratively removes trials from a 3D numpy array where any channel's standard deviation,
    after Z-scoring over time, exceeds a certain threshold. Iterates until no new trials are being removed.

    Parameters:
    data (np.ndarray): 3D numpy array of shape (trials, channels, timestamps).
    threshold (float): Threshold for Z-scores of standard deviations.
    trialnums (list, optional): List of trial numbers corresponding to the data.

    Returns:
    np.ndarray: Filtered data.
    list: Updated list of trial numbers (only if trialnums is provided).
    """
    initial_trial_count = data.shape[0]
    prev_trial_count = initial_trial_count

    while True:
        data, mask = remove_outlier_trials(data, threshold)
        if trialnums is not None:
            trialnums = [tn for idx, tn in enumerate(trialnums) if mask[idx]]

        current_trial_count = data.shape[0]
        if current_trial_count == prev_trial_count:
            break
        prev_trial_count = current_trial_count

    print(f"Removed {initial_trial_count - current_trial_count} trials")

    if trialnums is not None:
        return data, trialnums
    else:
        return data




def explained_variance(pca, X_new):
    # Project new data onto the PCA basis
    X_new_projected = pca.transform(X_new)
    # Calculate explained variance for each component
    explained_var = np.var(X_new_projected, axis=0)
    explained_var_ratio = explained_var / np.sum(explained_var)
    return explained_var_ratio

def match_derivatives(A, B): # Deprecated

    # Calculate the first derivatives of A and B
    dA = np.diff(A[:, :, -3:], axis=2)
    dB = np.diff(B[:, :, -3:], axis=2)

    # Calculate the second derivatives of A and B
    ddA = np.diff(dA, axis=2)
    ddB = np.diff(dB, axis=2)
    #     print(ddA)

    # Calculate the mean of the slopes at the end of A and the start of B
    mean_slope = (dA[:, :, -1] + dB[:, :, 0]) / 2

    # Calculate the mean of the second derivatives at the end of A and the start of B
    mean_dd = (ddA[:, :, -1] + ddB[:, :, 0]) / 2

    # Calculate the value at the point of interest
    values = A[:, :, -1] + mean_slope + mean_dd**2 / 2

    return values


def remove_artifact(lfp, saline, stim_start_index, stim_stop_index, split=True, pinch_zero=True,
                    zscore=False, n_pcs=3, align_window_size=50):
    """
    Removes artifact from LFP data around stimulation period.

    Args:
        lfp: (numpy.ndarray) The local field potential data. Shape: (n_stims, n_channels, n_samples).
        saline: (numpy.ndarray) The saline data. Shape: (n_stims, n_channels, n_samples).
        stim_start_index: (int) Start index of the stimulation.
        stim_stop_index: (int) Stop index of the stimulation.
        split: (bool) Whether to split the data into before, during, and after stimulation. Default is True.
        pinch_zero: (bool) Whether to pinch to zero in pca_process_removal function. Default is True.
        zscore: (bool) Whether to z-score the data in pca_process_removal function. Default is False.
        n_pcs: (int) Number of Principal Components for PCA. Default is 3.
        normalize_spectrogram: (bool) Whether to normalize the spectrogram. Default is False.
        block_out_transitions: (bool) Whether to block out transitions in the multitaper spectrogram. Default is True.
        align_window_size: (int) The number of samples to use to mean-shift different stim segments. Default is 50.
        time_halfbandwidth_product: (float) The time-half bandwidth product for multitaper. Default is 2.
        time_window_duration: (float) The duration of the time window for multitaper (in seconds). Default is 0.1.
        n_fft: (int) Number of FFT points for multitaper. Default is 256.
        stims: (list or int) Stimulation number(s) to process. If an integer is passed, it will be converted to a list. Default is 2.
        chs: (list or int or 'all') Channel number(s) to process. If 'all', process all channels. If an integer is passed, it will be converted to a list. Default is 0.

    Returns:
        H_cleaned: (numpy.ndarray) LFP data after artifact removal. Shape: (n_stims, n_channels, n_samples).
    """
    # Calculations for data prior to stimulation
    H_before_stims = lfp[:, :, :stim_start_index]
    H_before_stims = H_before_stims - H_before_stims.mean(axis=2, keepdims=True)

    if split:
        # Split data into before, during and after stimulation and apply artifact removal
        H_during_stim, S_during_stim = lfp[:, :, stim_start_index:stim_stop_index], saline[:, :, stim_start_index:stim_stop_index]
        H_after_stim, S_after_stim = lfp[:, :, stim_stop_index:], saline[:, :, stim_stop_index:]
        H_during_cleaned = pca_process_removal(H_during_stim, S_during_stim, zscore=zscore, pinch_zero=pinch_zero, n_pcs=n_pcs)
        H_after_cleaned = pca_process_removal(H_after_stim, S_after_stim, zscore=zscore, pinch_zero=pinch_zero, n_pcs=n_pcs)
    else:
        # If data is not split, apply artifact removal to the whole data after stimulation
        H_full_stim, S_full_stim = lfp[:, :, stim_start_index:], saline[:, :, stim_start_index:]
        H_full_cleaned = pca_process_removal(H_full_stim, S_full_stim, zscore=zscore, pinch_zero=pinch_zero, n_pcs=n_pcs)

    # Grab align_window_size size of ends and starts of segments
    if split:
        # Ensure continuity between segments
        H_before_end = H_before_stims[:, :, -align_window_size:]
        H_during_start = H_during_cleaned[:, :, :align_window_size]
        H_during_cleaned = (H_during_cleaned.T - H_during_start.mean(2).T + H_before_end.mean(2).T).T

        H_during_end = H_during_cleaned[:, :, -align_window_size:]
        H_after_start = H_after_cleaned[:, :, :align_window_size]

        H_after_cleaned = (H_after_cleaned.T - H_after_start.mean(2).T + H_during_end.mean(2).T).T
        H_cleaned = np.concatenate([H_before_stims, H_during_cleaned, H_after_cleaned], axis=2)

    else:
        # Ensure continuity between segments
        H_before_end = H_before_stims[:, :, -align_window_size:]
        H_full_start = H_full_cleaned[:, :, :align_window_size]
        H_full_cleaned = (H_full_cleaned.T - H_full_start.mean(2).T + H_before_end.mean(2).T).T
        H_cleaned = np.concatenate([H_before_stims, H_full_cleaned], axis=2)

    return H_cleaned

def remove_artifact_smoothedPCs(lfp, saline, stim_start_index, stim_stop_index, split=True, pinch_zero=True,
                    zscore=False, n_pcs=3, align_window_size=50):
    """
    Removes artifact from LFP data around stimulation period.

    Args:
        lfp: (numpy.ndarray) The local field potential data. Shape: (n_stims, n_channels, n_samples).
        saline: (numpy.ndarray) The saline data. Shape: (n_stims, n_channels, n_samples).
        stim_start_index: (int) Start index of the stimulation.
        stim_stop_index: (int) Stop index of the stimulation.
        split: (bool) Whether to split the data into before, during, and after stimulation. Default is True.
        pinch_zero: (bool) Whether to pinch to zero in pca_process_removal function. Default is True.
        zscore: (bool) Whether to z-score the data in pca_process_removal function. Default is False.
        n_pcs: (int) Number of Principal Components for PCA. Default is 3.
        normalize_spectrogram: (bool) Whether to normalize the spectrogram. Default is False.
        block_out_transitions: (bool) Whether to block out transitions in the multitaper spectrogram. Default is True.
        align_window_size: (int) The number of samples to use to mean-shift different stim segments. Default is 50.
        time_halfbandwidth_product: (float) The time-half bandwidth product for multitaper. Default is 2.
        time_window_duration: (float) The duration of the time window for multitaper (in seconds). Default is 0.1.
        n_fft: (int) Number of FFT points for multitaper. Default is 256.
        stims: (list or int) Stimulation number(s) to process. If an integer is passed, it will be converted to a list. Default is 2.
        chs: (list or int or 'all') Channel number(s) to process. If 'all', process all channels. If an integer is passed, it will be converted to a list. Default is 0.

    Returns:
        H_cleaned: (numpy.ndarray) LFP data after artifact removal. Shape: (n_stims, n_channels, n_samples).
    """
    # Calculations for data prior to stimulation
    H_before_stims = lfp[:, :, :stim_start_index]
    H_before_stims = H_before_stims - H_before_stims.mean(axis=2, keepdims=True)

    if split:
        # Split data into before, during and after stimulation and apply artifact removal
        H_during_stim, S_during_stim = lfp[:, :, stim_start_index:stim_stop_index], saline[:, :, stim_start_index:stim_stop_index]
        H_after_stim, S_after_stim = lfp[:, :, stim_stop_index:], saline[:, :, stim_stop_index:]
        H_during_cleaned = pca_process_removal_smoothedPCs(H_during_stim, S_during_stim, zscore=zscore, pinch_zero=pinch_zero, n_pcs=n_pcs)
        H_after_cleaned = pca_process_removal_smoothedPCs(H_after_stim, S_after_stim, zscore=zscore, pinch_zero=pinch_zero, n_pcs=n_pcs)
    else:
        # If data is not split, apply artifact removal to the whole data after stimulation
        H_full_stim, S_full_stim = lfp[:, :, stim_start_index:], saline[:, :, stim_start_index:]
        H_full_cleaned = pca_process_removal_smoothedPCs(H_full_stim, S_full_stim, zscore=zscore, pinch_zero=pinch_zero, n_pcs=n_pcs)

    # Grab align_window_size size of ends and starts of segments
    if split:
        # Ensure continuity between segments
        H_before_end = H_before_stims[:, :, -align_window_size:]
        H_during_start = H_during_cleaned[:, :, :align_window_size]
        H_during_cleaned = (H_during_cleaned.T - H_during_start.mean(2).T + H_before_end.mean(2).T).T

        H_during_end = H_during_cleaned[:, :, -align_window_size:]
        H_after_start = H_after_cleaned[:, :, :align_window_size]

        H_after_cleaned = (H_after_cleaned.T - H_after_start.mean(2).T + H_during_end.mean(2).T).T
        H_cleaned = np.concatenate([H_before_stims, H_during_cleaned, H_after_cleaned], axis=2)

    else:
        # Ensure continuity between segments
        H_before_end = H_before_stims[:, :, -align_window_size:]
        H_full_start = H_full_cleaned[:, :, :align_window_size]
        H_full_cleaned = (H_full_cleaned.T - H_full_start.mean(2).T + H_before_end.mean(2).T).T
        H_cleaned = np.concatenate([H_before_stims, H_full_cleaned], axis=2)

    return H_cleaned


def pca_process_removal(lfp, saline, zscore=False, pinch_zero=True, n_pcs=3, return_PCs = False):
    """
    Applies PCA-based artifact removal to Local Field Potential (LFP) data.

    Args:
        lfp (numpy.ndarray): The LFP data.
        saline (numpy.ndarray): The saline data.
        zscore (bool, optional): Whether to normalize the data. Default is False.
        pinch_zero (bool, optional): Whether to pinch the data epochs to start at 0. Default is True.
        n_pcs (int, optional): Number of Principal Components for PCA. Default is 3.
        return_PCs (bool, optional): Whether to return the PCs of the saline data. Default is False.

    Returns:
        H_after_cleaned (numpy.ndarray): LFP data after PCA-based artifact removal.
        s_after_pca (sklearn.decomposition._pca.PCA): PCA object of the saline data. Only returned if return_PCs is True.
    """
    # Stack channels and trials
    stacked_H_after_stim = np.vstack(lfp)
    stacked_S_after_stim = np.vstack(saline)

    # Normalize data
    if zscore:
        H_scaler = StandardScaler(with_mean=False).fit(stacked_H_after_stim)
        stacked_H_after_stim = H_scaler.transform(stacked_H_after_stim)
        S_scaler = StandardScaler(with_mean=False).fit(stacked_S_after_stim)
        stacked_S_after_stim = S_scaler.transform(stacked_S_after_stim)

    # Offset data to start at 0
    if pinch_zero:
        pinched_H_after_stim = (stacked_H_after_stim.T - stacked_H_after_stim[:, 0].T).T
        pinched_S_after_stim = (stacked_S_after_stim.T - stacked_S_after_stim[:, 0].T).T
    else:
        pinched_H_after_stim = stacked_H_after_stim
        pinched_S_after_stim = stacked_S_after_stim

    # Apply PCA to saline data
    s_after_pca = PCA(n_components=n_pcs, whiten=False).fit(pinched_S_after_stim)

    # Reconstruct LFP data using the PCs of the saline data
    H_after_pca_reconstr = s_after_pca.inverse_transform(s_after_pca.transform(pinched_H_after_stim))

    # Remove PCA reconstruction from LFP data
    H_after_cleaned = pinched_H_after_stim - H_after_pca_reconstr

    # Denormalize data
    if zscore:
        H_after_cleaned = H_scaler.inverse_transform(H_after_cleaned)

    H_after_cleaned = H_after_cleaned.reshape(lfp.shape)

    if return_PCs:
        return H_after_cleaned, s_after_pca
    return H_after_cleaned

def pca_process_removal_smoothedPCs(lfp, saline, zscore=False, pinch_zero=True, n_pcs=3, return_PCs = False):
    """
    Applies PCA-based artifact removal to Local Field Potential (LFP) data.

    Args:
        lfp (numpy.ndarray): The LFP data.
        saline (numpy.ndarray): The saline data.
        zscore (bool, optional): Whether to normalize the data. Default is False.
        pinch_zero (bool, optional): Whether to pinch the data epochs to start at 0. Default is True.
        n_pcs (int, optional): Number of Principal Components for PCA. Default is 3.
        return_PCs (bool, optional): Whether to return the PCs of the saline data. Default is False.

    Returns:
        H_after_cleaned (numpy.ndarray): LFP data after PCA-based artifact removal.
        s_after_pca (sklearn.decomposition._pca.PCA): PCA object of the saline data. Only returned if return_PCs is True.
    """
    # Stack channels and trials
    stacked_H_after_stim = np.vstack(lfp)
    stacked_S_after_stim = np.vstack(saline)

    # Normalize data
    if zscore:
        H_scaler = StandardScaler(with_mean=False).fit(stacked_H_after_stim)
        stacked_H_after_stim = H_scaler.transform(stacked_H_after_stim)
        S_scaler = StandardScaler(with_mean=False).fit(stacked_S_after_stim)
        stacked_S_after_stim = S_scaler.transform(stacked_S_after_stim)

    # Offset data to start at 0
    if pinch_zero:
        pinched_H_after_stim = (stacked_H_after_stim.T - stacked_H_after_stim[:, 0].T).T
        pinched_S_after_stim = (stacked_S_after_stim.T - stacked_S_after_stim[:, 0].T).T
    else:
        pinched_H_after_stim = stacked_H_after_stim
        pinched_S_after_stim = stacked_S_after_stim

    # Apply PCA to saline data
    s_after_pca = PCA(n_components=n_pcs, whiten=False).fit(pinched_S_after_stim)

    s_after_pca_components_smoothed = np.zeros_like(s_after_pca.components_)
    # Low-pass filter the PCs
    fs = 1000  # Sampling frequency
    cutoff = 10  # Desired cutoff frequency of the filter, Hz
    for i in range(n_pcs):
        filtered_pc = lowpass_filter(s_after_pca.components_[i,:], cutoff, fs, order=5)
        s_after_pca_components_smoothed[i,:] = filtered_pc
    s_after_pca.components_ = s_after_pca_components_smoothed

    # Reconstruct LFP data using the PCs of the saline data
    H_after_pca_reconstr = s_after_pca.inverse_transform(s_after_pca.transform(pinched_H_after_stim))

    # Remove PCA reconstruction from LFP data
    H_after_cleaned = pinched_H_after_stim - H_after_pca_reconstr

    # Denormalize data
    if zscore:
        H_after_cleaned = H_scaler.inverse_transform(H_after_cleaned)

    H_after_cleaned = H_after_cleaned.reshape(lfp.shape)

    if return_PCs:
        return H_after_cleaned, s_after_pca
    return H_after_cleaned

# low pass filter PCs
from scipy.signal import butter, filtfilt
def butter_lowpass(cutoff, fs, order=5):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return b, a
def lowpass_filter(data, cutoff, fs, order=5):
    b, a = butter_lowpass(cutoff, fs, order=order)
    y = filtfilt(b, a, data)
    return y