import neo
import struct
import numpy as np
import scipy.io as sio
import pandas as pd
import sys
from mne import time_frequency as mntf
from spectral_connectivity import Multitaper, Connectivity
from math import ceil, log2
from scipy.signal import coherence as coh
from scipy.signal import hamming, csd, welch
from scipy import signal
from tensorpac import Pac
from tensorpac.signals import pac_signals_wavelet
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from scipy.interpolate import griddata
from scipy.stats import permutation_test


def read_ns2(filename, has_LED_stim=True, single_LED_stim=False, has_laser_stim=False, arr_size=32):
    """
    Reads in a Ripple ns2 file
    Inputs:
        filename: string pointing to file
        has_LED_stim (optional, default True): whether there was stim, and stim data should be returned
    Outputs:
        data_rec: recorded LFP data
        data_stim (optional, only returned if has_LED_stim is true): recorded stimulation data
        start_xipp_time: the Xippmex start time, used for synchronizing clocks
    """
    # Get the start time from the header
    fid = open(filename, 'rb')
    fid.seek(282)
    start_xipp_time = struct.unpack('i', fid.read(4))[0]
    # Load the recorded data
    datafile = neo.io.BlackrockIO(filename=filename)
    data = datafile.read_segment().analogsignals
    if arr_size == 16:
        data_rec = data[0].as_array()[:, np.r_[0:16]].T
    elif arr_size == 32:
        data_rec = data[0].as_array()[:, np.r_[0:16, 32:48]].T
    else:
        data_rec = data[0].as_array()[:, np.r_[0:32, 32:64]].T
    if has_LED_stim:
        if single_LED_stim:
            data_stim = np.asarray(data[1])
        else:
            data_stim = np.asarray(data[1][:, range(1, 12, 1)])
        return [data_rec, data_stim, start_xipp_time]
    elif has_laser_stim:
        data_stim = np.asarray(data[1][:, 0])
        return [data_rec, data_stim, start_xipp_time]
    return [data_rec, start_xipp_time]

def read_ns2_no_LFP(filename, has_LED_stim=True, single_LED_stim=False, has_laser_stim=False):
    """
    Reads in a Ripple ns2 file, which did not have LFP data recorded
    Inputs:
        filename: string pointing to file
        has_LED_stim (optional, default True): whether there was stim, and stim data should be returned
    Outputs:
        data_rec: recorded LFP data
        data_stim (optional, only returned if has_LED_stim is true): recorded stimulation data
        start_xipp_time: the Xippmex start time, used for synchronizing clocks
    """
    # Get the start time from the header
    fid = open(filename, 'rb')
    fid.seek(282)
    start_xipp_time = struct.unpack('i', fid.read(4))[0]
    # Load the recorded data
    datafile = neo.io.BlackrockIO(filename=filename)
    data = datafile.read_segment().analogsignals
    if has_LED_stim:
        if single_LED_stim:
            data_stim = np.asarray(data[0])
        else:
            data_stim = np.asarray(data[0][:, range(4, 12, 2)])
        return [data_stim, start_xipp_time]
    elif has_laser_stim:
        data_stim = np.asarray(data[0][:, 0])
        return [data_stim, start_xipp_time]
    return [start_xipp_time]

def keep_good_channels_date(data, data_info, date, axis=0):
    """
    Removes bad channels from recorded data,, given a date that the data was recorded on
    """
    row = data_info[data_info.Date == date]
    good_chs_a_row = row['Good_channels_A'].tolist()[0]
    good_chs_b_row = row['Good_channels_B'].tolist()[0]
    # if good_chs_a_row is nan, then there are no good channels
    if type(good_chs_a_row) == float:
        if np.isnan(good_chs_a_row):
            good_chs_A = []
    else:
        good_chs_A = list(map(int, good_chs_a_row.split(', ')))
    if type(good_chs_b_row) == float:
        if np.isnan(good_chs_b_row):
            good_chs_B = []
    else:
        good_chs_B = list(map(int, good_chs_b_row.split(', ')))
    data = keep_good_channels(data, good_chs_A, good_chs_B, axis)
    return data

def keep_good_channels(data, good_chs_A, good_chs_B, axis=0):
    """
    Removes bad channels from recorded data, given a list of good channels on sides A and B
    """
    good_chs_A = np.asarray(good_chs_A) - 1
    good_chs_B = np.asarray(good_chs_B) - 1 + 16
    good_chs = np.hstack([good_chs_A, good_chs_B])
    # convert good_chs to int
    good_chs = good_chs.astype(int)
    data = np.take(data, good_chs, axis)
    return data

def nextpow2(x):
    return 2**ceil(log2(abs(x)))

def timefreq_coherence(signals, sample_frequency, partition_seconds=20, want_f=False, want_phase=False, nfft_multiplier=1):
    """
    Older function from elife analysis
    Takes in data matrix and returns matrix of coherences for 20 second
    partitions using windows of 2 seconds each, and discarding remainder of 2 seconds
    """
    signals = signals.T
    partition_size = partition_seconds * sample_frequency
    num_partitions = int(signals.shape[1] // partition_size)
    Nwin = int(partition_size // 10) # this yields number of samples for a tenth of partition seconds
    nperseg = Nwin
    nfft = nfft_multiplier*nextpow2(Nwin) #16384
    ovlp = int(Nwin/2)
    timefreq_mm = []
    for partition_i in range(num_partitions):
        partition = signals[:, partition_i*(int(partition_size)):(partition_i+1)*(int(partition_size))]
        mm = np.zeros((32, 32, int(nfft/2+1)))
        for from_index in range(32):
            for to_index in range(from_index+1, 32):
                if want_phase:
                    c = csd(partition[from_index,:], partition[to_index,:], sample_frequency,
                            hamming(Nwin), nperseg=nperseg, nfft=nfft, noverlap=ovlp)
                    mm[from_index, to_index] = np.angle(c[1])
                    mm[to_index, from_index] = -np.angle(c[1])
                else:
                    c = coh(partition[from_index,:], partition[to_index,:], sample_frequency,
                            hamming(Nwin), nperseg=nperseg, nfft=nfft, noverlap=ovlp)
                    mm[from_index, to_index] = c[1]
                    mm[to_index, from_index] = c[1]
        if not want_phase:
            mm += np.dstack([np.identity(32)]*int(nfft/2+1))
        timefreq_mm.append(mm)
    timefreq_mm = np.array(timefreq_mm)
    if want_f:
        return (timefreq_mm, c[0])
    return timefreq_mm

## Return indexes of beginning and end of a frequency band for a given (sorted)
## frequency array
def get_freq_band_indices(frequencies, low, high):
    first = True
    for i in range(len(frequencies)):
        if first and frequencies[i] > low:
            low_index = i
            first = False
        if frequencies[i] > high:
            high_index = i
            break
    return [low_index, high_index]

def make_graph_positions(good_chs_A, good_chs_B):
    """
    Given a list of good channels, returns a list of their positions, where dict key is sorted index (ie. not actual channel number)
    """
    elec_x = np.asarray([4, 4, 3, 2, 2, 2, 1, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 5, 6, 6, 7, 8, 7, 7, 7, 6, 6, 6, 5, 5, 5])*0.75
    elec_y = np.asarray([3, 1, 2, 1, 5, 3, 4, 2, 8, 6, 9, 7, 6, 4, 8, 5, 7, 9, 8, 9, 7, 8, 5, 6, 2, 4, 3, 5, 1, 6, 4, 2])*0.75
    # turn the good channels of A and B into list indexes
    good_chs_A = np.asarray(good_chs_A)-1
    good_chs_B = np.asarray(good_chs_B)-1+16
    good_chs = np.hstack([good_chs_A, good_chs_B])
    positions = {}
    for i, good_ch in enumerate(good_chs):
        # grab locations and add to pos
        positions[i] = [elec_x[good_ch], elec_y[good_ch]]
    return positions

def process_matlab_data_noxipp(mat_filename, stimmed, trial_adder=0):
    """
    Performs a whole host of actions on recorded Matlab data to output 3 pandas dataframes with data information
    """
    mat = sio.loadmat(mat_filename, struct_as_record=False)
    num_trials = mat['data_segment'].shape[1]

    # Load log file
    date = mat_filename[:-22]
    timestamp = mat_filename[-12:-4]
    logname = date+"log_" + timestamp + ".csv"
    log = pd.read_csv(logname, skipinitialspace=True)
    num_trials_log = log.trial.iloc[-1]
    trial_dicts = []
    trial_xys = []
    trial_timestamps = []
    for trial_i in range(0, num_trials_log):
        trial_num = trial_i + 1 + trial_adder
        trial_log = log[log.trial == trial_i + 1]

        if max(trial_log.event == 'success', default=0) == 1:
            trial_end_xipp_time = trial_log[trial_log.event == 'success'].xippmex_time  # end time
        else:  # only include successful trials # hardcoded
            continue
        go_tone_xipp_time = trial_log[trial_log.event == 'go_tone'].xippmex_time  # go tone time
        target_touch_xipp_time = trial_log[trial_log.event == 'end_target_touched'].xippmex_time  # touch time
        target_shown_xipp_time = trial_log[trial_log.event == 'end_target_shown'].xippmex_time  # target show time
        start_task_xipp_time = trial_log[trial_log.event == 'trialstart'].xippmex_time  # task start time

        # log the  start_target_left xipp_time if it is in the log
        if max(trial_log.event == 'start_target_left', default=0) == 1:
            start_target_left_xipp_time = trial_log[trial_log.event == 'start_target_left'].xippmex_time
            start_target_left_index = int((start_target_left_xipp_time) / 30)
        else:
            start_target_left_xipp_time = None
            start_target_left_index = None

        target_shown_index_noxipp = int((target_shown_xipp_time) / 30)
        go_tone_index_noxipp = int((go_tone_xipp_time) / 30)
        trial_end_index_noxipp = int((trial_end_xipp_time) / 30)
        target_touch_index_noxipp = int((target_touch_xipp_time) / 30)
        reach_time = target_touch_index_noxipp - go_tone_index_noxipp
        
        reach_time_matlab = mat['data_segment'][0, trial_i].beep_reachtime[0][0] # if not then nan

        trial_dict = {'trial_num': trial_num, 'start_task_xipp_time': start_task_xipp_time,
                      'end_target_shown_xipp_time': target_shown_xipp_time, 'go_tone_xipp_time': go_tone_xipp_time,
                      'target_touch_xipp_time': target_touch_xipp_time, 'trial_end_xipp_time': trial_end_xipp_time,
                      'completion_time': mat['data_segment'][0, trial_i].completion_Time[0][0],
                      'angle': mat['data_segment'][0, trial_i].Angle[0][0],
                      'successful': mat['data_segment'][0, trial_i].Successful[0][0],
                      'circle_size': mat['data_segment'][0, trial_i].Parameters[0, 0].startCircleSize[0, 0],
                      'wait_time_up': mat['data_segment'][0, trial_i].Parameters[0, 0].waitTimeBeforeGoToneUpper[0, 0],
                      'target_shown_index_noxipp': target_shown_index_noxipp, 'go_tone_index_noxipp': go_tone_index_noxipp,
                      'trial_end_index_noxipp': trial_end_index_noxipp, 'target_touch_index_noxipp': target_touch_index_noxipp,
                      'reach_time': reach_time, 'reach_time_matlab': reach_time_matlab, 'start_target_left_xipp_time': start_target_left_xipp_time,
                      'start_target_left_index': start_target_left_index}
        if stimmed:
            trial_dict['stimmed'] = mat['data_segment'][0, trial_i].stimmed[0][0]
            trial_dict['stim_amplitude'] = mat['data_segment'][0, trial_i].Parameters[0, 0].amplitude[0, 0]

        trial_dicts.append(trial_dict)

        # Get reach path
        go_tone_from_trial_s = (int(go_tone_xipp_time) - int(start_task_xipp_time)) / 30000
        target_touch_from_trial_s = (int(target_touch_xipp_time) - int(start_task_xipp_time)) / 30000
        mat_timestamps = mat['data_segment'][0, trial_i].timeStamp.tolist()[0]
        mat_ts_start_idx = np.argmin(np.abs(np.array(mat_timestamps) - go_tone_from_trial_s))
        mat_ts_end_idx = np.argmin(np.abs(np.array(mat_timestamps) - target_touch_from_trial_s))
        trial_x = mat['data_segment'][0, trial_i].x.tolist()[mat_ts_start_idx-1:mat_ts_end_idx] # IMPORTANT - ADDED -1 to get reach path before go tone
        trial_y = mat['data_segment'][0, trial_i].y.tolist()[mat_ts_start_idx-1:mat_ts_end_idx] # IMPORTANT - ADDED -1 to get reach path before go tone

        # make list of xippmex times corresponding to xs and ys
        trial_xy_timestamps =  mat_timestamps[mat_ts_start_idx-1:mat_ts_end_idx] # IMPORTANT - ADDED -1 to get reach path before go tone
        trial_xy_xippmex_timestamps = int(start_task_xipp_time) + np.asarray(trial_xy_timestamps)*30000

        if len(trial_x) == 0:
            trial_xy = -1
            trial_timestamps.append(0)
        else:
            trial_xy = np.hstack([trial_x, trial_y, np.reshape(trial_xy_xippmex_timestamps, (-1,1))])
            trial_timestamps.append(trial_xy_timestamps)
        trial_xys.append(trial_xy)
        

    return [trial_dicts, trial_xys, trial_timestamps, num_trials_log]

def process_matlab_data(mat_filename, stimmed, start_xipp_time, trial_adder=0, event = 'go_tone'):
    """
    Performs a whole host of actions on recorded Matlab data to output 3 pandas dataframes with data information
    """
    mat = sio.loadmat(mat_filename, struct_as_record=False)
    num_trials = mat['data_segment'].shape[1]

    # Load log file
    date = mat_filename[:-22]
    timestamp = mat_filename[-12:-4]
    if timestamp == '09-57-34':
        timestamp = '09-57-35'
    if timestamp == '11-51-00':
        timestamp = '11-51-01'
    logname = date+"log_" + timestamp + ".csv"
    log = pd.read_csv(logname, skipinitialspace=True)
    num_trials_log = log.trial.iloc[-1]

    trial_dicts = []
    trial_xys = []
    trial_timestamps = []
    for trial_i in range(0, num_trials_log):
        trial_num = trial_i + 1 + trial_adder
        trial_log = log[log.trial == trial_i + 1]

        if max(trial_log.event == 'success', default=0) == 1:
            trial_end_xipp_time = trial_log[trial_log.event == 'success'].xippmex_time  # end time
        else:  # only include successful trials # hardcoded
            continue
        go_tone_xipp_time = trial_log[trial_log.event == 'go_tone'].xippmex_time  # go tone time
        target_touch_xipp_time = trial_log[trial_log.event == 'end_target_touched'].xippmex_time  # touch time
        target_shown_xipp_time = trial_log[trial_log.event == 'end_target_shown'].xippmex_time  # target show time
        start_task_xipp_time = trial_log[trial_log.event == 'trialstart'].xippmex_time  # task start time

        # log the  start_target_left xipp_time if it is in the log
        if max(trial_log.event == 'start_target_left', default=0) == 1:
            start_target_left_xipp_time = trial_log[trial_log.event == 'start_target_left'].xippmex_time
            start_target_left_index = int((start_target_left_xipp_time - start_xipp_time) / 30)
        else:
            start_target_left_xipp_time = None
            start_target_left_index = None

        target_shown_index = int((target_shown_xipp_time - start_xipp_time) / 30)
        go_tone_index = int((go_tone_xipp_time - start_xipp_time) / 30)
        trial_end_index = int((trial_end_xipp_time - start_xipp_time) / 30)
        target_touch_index = int((target_touch_xipp_time - start_xipp_time) / 30)
        reach_time = target_touch_index - go_tone_index

        trial_dict = {'trial_num': trial_num, 'start_task_xipp_time': start_task_xipp_time,
                      'end_target_shown_xipp_time': target_shown_xipp_time, 'go_tone_xipp_time': go_tone_xipp_time,
                      'target_touch_xipp_time': target_touch_xipp_time, 'trial_end_xipp_time': trial_end_xipp_time,
                      'completion_time': mat['data_segment'][0, trial_i].completion_Time[0][0],
                      'angle': mat['data_segment'][0, trial_i].Angle[0][0],
                      'successful': mat['data_segment'][0, trial_i].Successful[0][0],
                      'circle_size': mat['data_segment'][0, trial_i].Parameters[0, 0].startCircleSize[0, 0],
                      'wait_time_up': mat['data_segment'][0, trial_i].Parameters[0, 0].waitTimeBeforeGoToneUpper[0, 0],
                      'target_shown_index': target_shown_index, 'go_tone_index': go_tone_index,
                      'trial_end_index': trial_end_index, 'target_touch_index': target_touch_index,
                      'reach_time': reach_time, 'start_target_left_xipp_time': start_target_left_xipp_time,
                      'start_target_left_index': start_target_left_index}
        if stimmed:
            trial_dict['stimmed'] = mat['data_segment'][0, trial_i].stimmed[0][0]
            trial_dict['stim_amplitude'] = mat['data_segment'][0, trial_i].Parameters[0, 0].amplitude[0, 0]

        trial_dicts.append(trial_dict)

        # Get reach path
        if event == 'go_tone':
            go_tone_from_trial_s = (int(go_tone_xipp_time) - int(start_task_xipp_time)) / 30000
        elif event == 'end_target_shown':
            go_tone_from_trial_s = (int(target_shown_xipp_time) - int(start_task_xipp_time)) / 30000
        target_touch_from_trial_s = (int(target_touch_xipp_time) - int(start_task_xipp_time)) / 30000
        mat_timestamps = mat['data_segment'][0, trial_i].timeStamp.tolist()[0]
        mat_ts_start_idx = np.argmin(np.abs(np.array(mat_timestamps) - go_tone_from_trial_s)) 
        mat_ts_end_idx = np.argmin(np.abs(np.array(mat_timestamps) - target_touch_from_trial_s))
        trial_x = mat['data_segment'][0, trial_i].x.tolist()[mat_ts_start_idx-1:mat_ts_end_idx] # IMPORTANT - ADDED -1 to get reach path before go tone
        trial_y = mat['data_segment'][0, trial_i].y.tolist()[mat_ts_start_idx-1:mat_ts_end_idx] # IMPORTANT - ADDED -1 to get reach path before go tone

        # make list of xippmex times corresponding to xs and ys
        trial_xy_timestamps =  mat_timestamps[mat_ts_start_idx-1:mat_ts_end_idx] # IMPORTANT - ADDED -1 to get reach path before go tone
        trial_xy_xippmex_timestamps = int(start_task_xipp_time) + np.asarray(trial_xy_timestamps)*30000

        if len(trial_x) == 0:
            trial_xy = -1
            trial_timestamps.append(0)
        else:
            trial_xy = np.hstack([trial_x, trial_y, np.reshape(trial_xy_xippmex_timestamps, (-1,1))])
            trial_timestamps.append(trial_xy_timestamps)
        trial_xys.append(trial_xy)

    return [trial_dicts, trial_xys, trial_timestamps, num_trials_log]

def car(lfp, axis=0):
    """
    Performs common average referencing
    lfp input first dimension is channels
    """
    return lfp - lfp.mean(axis, keepdims=True)

def process_epochs(lfp, trial_dicts):
    """
    Splits the trial_dicts output of process_matlab_data function into three epochs
    """
    inform_epochs = []
    move_epochs = []
    hold_epochs = []
    for trial_dict in trial_dicts:
        inform_epoch = lfp[:, trial_dict['target_shown_index']:trial_dict['go_tone_index']]
        move_epoch = lfp[:, trial_dict['go_tone_index']:trial_dict['target_touch_index']]
        hold_epoch = lfp[:, trial_dict['target_touch_index']:trial_dict['trial_end_index']]
        inform_epochs.append(inform_epoch)
        move_epochs.append(move_epoch)
        hold_epochs.append(hold_epoch)
    return [inform_epochs, move_epochs, hold_epochs]


def compute_tf(lfp, method='kramer_mtpr', upper_freq=500, fs=1000, n_jobs=1, output='power', n_per_seg=200, n_overlap=None, n_fft=512, minlen=200,
               time_halfbandwidth_product = 3.5, time_window_duration=.25, time_window_step=.125, expectation_type='trials_tapers'):
    """
    Computes the time-frequency decomposition of lfp data, with several methods implemented.
    Default method uses multitaper from the Kramer github repository, which I have found to be best.
    lfp should be in the shape (channels, trials, time) but planning to update to be in (trials, channels, time)
    Note that kramer mtpr averages over trials; if you want to get a value for every trial you need to change the expectation_type parameter
    """
    if minlen:
        if lfp.shape[1] < minlen:
            return [-1, -1]
    
    if method == 'mtpr':
        freqs = np.arange(2.5, upper_freq, 2.5)
        nc = np.concatenate([[.25, .25, .5, .5, 1, 1, 2, 2, 4, 4, 5, 5, 6, 6], np.ones(freqs.size-14)*7])
        # nc = freqs/10
        d = lfp.reshape(1, lfp.shape[0], lfp.shape[1])
        tf = mntf.tfr_array_multitaper(d, sfreq=fs, freqs=freqs, n_cycles=nc, time_bandwidth=6,
                                    output=output, n_jobs=n_jobs) # in epochs, elecs, freqs, time
        tf = tf[0]
        
    elif method == 'welch':
        if not n_overlap:
            n_overlap = n_per_seg // 2
        n_fft = n_fft
        tf, freqs = mntf.psd_array_welch(lfp.reshape(1, lfp.shape[0], lfp.shape[1]), fs, n_per_seg=n_per_seg, n_overlap=n_overlap, n_fft=n_fft, n_jobs=n_jobs, verbose='CRITICAL')
        tf = tf[0]
        
    elif method == 'scipy_welch':
        n_fft = n_fft
        freqs, tf = welch(lfp, fs=fs, nperseg=n_per_seg, axis=1, nfft=n_fft, noverlap=n_overlap)
        
    elif method == 'kramer_mtpr':
        m = Multitaper(time_series=lfp.T,
               sampling_frequency=fs,
               time_halfbandwidth_product=time_halfbandwidth_product,
               time_window_duration=time_window_duration,
               time_window_step=time_window_step,
               n_fft_samples=n_fft
               )
        c = Connectivity.from_multitaper(m, expectation_type=expectation_type)
        tf = c.power() # if including trials, then in time, trials, freqs, elecs
        if len(tf.shape) == 3:
            tf = np.swapaxes(tf, 0, 2) # now in elecs, freqs, time
        elif len(tf.shape) == 4:
            tf = np.swapaxes(tf, 0, 3)
            tf = np.swapaxes(tf, 0, 1) # now in trials, elecs, freqs, time
        freqs = c.frequencies
        
    else:
        Exception("Improper method.")
    return [tf, freqs]

def compute_tf_conn(lfp, method='kramer_coh', fs=1000):
    if lfp.shape[1] < 100:
        return [-1, -1]
    if method == 'kramer_coh':
        m = Multitaper(time_series=lfp.T,
               sampling_frequency=fs,
               time_halfbandwidth_product=3,
               time_window_duration=0.05,#0.1,
               time_window_step=0.01,#0.05,
              n_fft_samples=512)
        c = Connectivity.from_multitaper(m)
        tf = c.coherence_magnitude() # in time, freqs, elecs, elecs
        tf = np.swapaxes(tf, 0, 3) # now in elecs, freqs, elecs, time
        tf = np.swapaxes(tf, 1, 2) # now in elecs, elecs, freqs, time
        freqs = m.frequencies[:int(m.frequencies.size/2)]
    else:
        Exception("Improper method.")
    return [tf, freqs]
        
        
def compute_tf_conn_bands(lfp, freq_ranges, method='kramer_coh', fs=1000, triu=True):
    [tf, freqs] = compute_tf_conn(lfp, method=method, fs=fs)
    if type(tf) == int:
        if tf == -1:
            return dict.fromkeys(freq_ranges.keys(), -1)
    tf_bands = {}
    for band in freq_ranges.keys():
        start_index, end_index = get_freq_band_indices(freqs, freq_ranges[band][0], freq_ranges[band][1])
        band_coh = tf[:, :, start_index:end_index]#,:]
        tf_bands[band] = band_coh.mean(axis=2) # now as elecs, elecs, time
        if triu: # get upper triangle
            tf_bands[band] = tf_bands[band][np.triu_indices(tf_bands[band].shape[0], 1)]
    return tf_bands
        
def compute_tf_bands(lfp, freq_ranges, method='mtpr', upper_freq=500, fs=1000, n_jobs=1, output='power', n_per_seg=200, n_overlap=None):
    [tf, freqs] = compute_tf(lfp, method=method, upper_freq=upper_freq, fs=fs, n_jobs=n_jobs, output=output, n_per_seg=n_per_seg, n_overlap=n_overlap)
    if type(tf) == int:
        if tf == -1:
            return dict.fromkeys(freq_ranges.keys(), -1)
    tf_bands = {}
    for band in freq_ranges.keys():
        start_index, end_index = get_freq_band_indices(freqs, freq_ranges[band][0], freq_ranges[band][1])
        band_coh = tf[:,start_index:end_index]#,:]
        tf_bands[band] = band_coh.mean(axis=1)
    return tf_bands

def get_freq_band_indices(frequencies, low, high):
    first = True
    for i in range(len(frequencies)):
        if first and frequencies[i] > low:
            low_index = i
            first = False
        if frequencies[i] > high:
            high_index = i
            break
    return [low_index, high_index]



def calc_power(sig, sig_before, f_low, f_up,average = True,norm=True):
    # calulate power of a singal in certain frequency range
    # Normalizes the power to a baseline signal power 
    power = np.zeros(len(sig))
    for ch in range(len(sig)):
        signal1 = sig[ch]
        signal1_before = sig_before[ch]

        # filter signals to 30-60 hz
        fs = 1000
        b, a = signal.butter(3, [f_low/(fs/2), f_up/(fs/2)], btype='band')
        signal1 = signal.filtfilt(b, a, signal1)
        signal1_before = signal.filtfilt(b, a, signal1_before)

        # power of signal
        f, Pxx = signal.welch(signal1, fs, nperseg=128)
        power[ch] = Pxx.mean()

        # power of singal before
        f, Pxx = signal.welch(signal1_before, fs, nperseg=128)

        # normalize 
        if norm == True:
            power[ch] = power[ch] / Pxx.mean()
        else:
            power[ch] = power[ch]
        
    if average:
        return(np.mean(power))
    else:
        return(power)
    

def calculate_comod(lfp_trial_data,low_f_pha, high_f_pha, low_f_amp, high_f_amp):

    # parameters
    f_pha = (low_f_pha, high_f_pha, 1, .05)
    f_amp = (low_f_amp, high_f_amp, 1, 1)

    k = 2 # method to compute comodulagram
    j = 4 # normalization tehcnique 

    # pac function setup
    p = Pac((k, 2, j), f_pha, f_amp, dcomplex='wavelet')

    # etract all of the phases and amplitudes
    phases = p.filter(1000, lfp_trial_data, ftype='phase', n_jobs=1)
    amplitudes = p.filter(1000, lfp_trial_data, ftype='amplitude', n_jobs=1)

    # fit the pac
    comod = p.fit(phases, amplitudes,verbose = False)

    return comod.mean(-1)

def theta_phase_at_go_tone(lfp_plan,lfp_all):
    # filter curr_lfp_all into theta band
    fs = 1000
    f_low = 4
    f_up = 10
    b, a = signal.butter(3, [f_low/(fs/2), f_up/(fs/2)], btype='band')

    curr_lfp_all_theta = signal.filtfilt(b, a, lfp_all)

    # calculate phase of theta band
    phase = np.angle(signal.hilbert(curr_lfp_all_theta))

    return phase[500+len(lfp_plan)]

def theta_phase_at_end_target_shown(lfp_all):
    # filter curr_lfp_all into theta band
    fs = 1000
    f_low = 4
    f_up = 10
    b, a = signal.butter(3, [f_low/(fs/2), f_up/(fs/2)], btype='band')

    curr_lfp_all_theta = signal.filtfilt(b, a, lfp_all)

    # calculate phase of theta band
    phase = np.angle(signal.hilbert(curr_lfp_all_theta))
   
    return phase[500]

# heatmap using griddata
def heatmap32(z,cmin = 0,cmax = 0): 
    x = np.array([4,4,5,6,6,6,7,7,7,7,6,6,5,5,5,4,4,4,3,2,2,1,0,1,1,1,2,2,2,3,3,3])
    y = np.array([6,8,7,8,4,6,5,7,1,3,0,2,3,5,1,4,2,0,1,0,2,1,4,3,7,5,6,4,8,3,7,5])

    # Create a grid
    grid_x, grid_y = np.mgrid[min(x):max(x):100j, min(y):max(y):100j]

    # Reshape z to fit the meshgrid if needed
    Z = griddata((x, y), z, (grid_x, grid_y), method='cubic')

    # Plotting the heatmap using pcolormesh
    if cmin != 0 and cmax != 0:
        plt.pcolormesh(grid_x, grid_y, Z, shading='auto', cmap='viridis',vmin = cmin,vmax = cmax)
    else:
        plt.pcolormesh(grid_x, grid_y, Z, shading='auto', cmap='viridis')
    plt.colorbar(label='Intensity')
    plt.xlabel('X Coordinate')
    plt.ylabel('Y Coordinate')
    plt.title('Heatmap using pcolormesh')

    # add electrode locations
    plt.scatter(x, y, c='black')

    # add grey electrodes when z is 0
    for i in range(len(z)):
        if z[i] == 0:
            plt.scatter(x[i], y[i], c='grey')
    # Format plot
    plt.ylim(-1,9)
    plt.xlim(-1,8)

def heatmap_64ch_array(z,all_good_ch,cmin = 0,cmax = 0):
    # Channel locations
    x = [7, 9, 11, 13, 4, 6, 8, 10, 12, 14, 16, 3, 5, 7, 9, 11, 13, 15, 17, 2,
                4, 6, 8, 10, 12, 14, 16, 18, 3, 5, 7, 9, 11, 13, 15, 17, 2, 4, 6, 8,
                10, 12, 14, 16, 18, 3, 5, 7, 9, 11, 13, 15, 17, 4, 6, 8, 10, 12, 14, 16, 7, 9, 11, 13]

    y = [1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 4,
                4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6,
                6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9]

    # Remapping indices (adjusted for Python 0-based indexing)
    index_mapping = [1, 0, 3, 2, 12, 11, 14, 13, 16, 15, 18, 17, 29, 28, 31, 30, 32, 33, 34, 35, 45, 46, 47, 48, 49, 50, 51, 52, 60, 61, 62, 63,
                      54, 53, 56, 55, 58, 57, 36, 59, 38, 37, 40, 39, 42, 41, 44, 43, 19, 20, 21, 22, 23, 24,25,26,27,4,5,6,7,8,9,10]

    array_map = np.zeros(64)
    j = 0
    for i in all_good_ch:
        array_map[index_mapping[i-1]] = z[j]
        j += 1
        
    # Create a grid
    grid_x, grid_y = np.mgrid[min(x):max(x):100j, min(y):max(y):100j]

    # Reshape z to fit the meshgrid if needed
    Z = griddata((x, y), array_map, (grid_x, grid_y), method='cubic')

    # Plotting the heatmap using pcolormesh
    if cmin != 0 and cmax != 0:
        plt.pcolormesh(grid_x, grid_y, Z, shading='auto', cmap='viridis',vmin = cmin,vmax = cmax)
    else:
        plt.pcolormesh(grid_x, grid_y, Z, shading='auto', cmap='viridis')
    plt.colorbar(label='Intensity')
    plt.xlabel('X Coordinate')
    plt.ylabel('Y Coordinate')
    plt.title('Heatmap using pcolormesh')

    # add electrode locations
    plt.scatter(x, y, c='white')
    
    # plot good electrodes in white
    for i in all_good_ch:
        plt.scatter(x[index_mapping[i-1]], y[index_mapping[i-1]], c='black')
    # Format plot
    plt.ylim(0,10)
    plt.xlim(1,19)

    return 

def heatmap_significance(z,ax,compare,p,mult_comparisons = False):
    x = np.array([4,4,5,6,6,6,7,7,7,7,6,6,5,5,5,4,4,4,3,2,2,1,0,1,1,1,2,2,2,3,3,3])
    y = np.array([6,8,7,8,4,6,5,7,1,3,0,2,3,5,1,4,2,0,1,0,2,1,4,3,7,5,6,4,8,3,7,5])
    x_sig = []
    y_sig = []
    for ch in range(32):
        # one sample t test to compare if test is greater than 0
        from scipy.stats import ttest_1samp
        t_stat, p_val = ttest_1samp(z[:,ch], compare)
        if mult_comparisons:
            p_val = p_val*32
        if p_val < p:
            x_sig.append(x[ch])
            y_sig.append(y[ch])
    # add electrode locations
    ax.scatter(x_sig, y_sig, c='white',s = 6, marker = '*')


def perm_test_med(group1,group2):
    # Define the statistic function (e.g., difference of means)
    def statistic(x, y):
        return np.median(x) - np.median(y)

    # Perform the permutation test
    perm_test = permutation_test((group1, group2), statistic, permutation_type='independent', n_resamples=1000)
    return perm_test.statistic


def permutation_median_test(sample1, sample2, num_permutations=10000):
    """
    Perform a permutation test to compare the medians of two independent samples.
    
    Parameters:
    sample1 (array-like): First sample of numerical values.
    sample2 (array-like): Second sample of numerical values.
    num_permutations (int): Number of permutations to perform (default: 10,000).
    
    Returns:
    p_value (float): The p-value of the test.
    observed_median_diff (float): The observed difference in medians.
    """
    sample1 = np.array(sample1)
    sample2 = np.array(sample2)
    
    observed_median_diff = np.median(sample1) - np.median(sample2)
    
    combined = np.concatenate([sample1, sample2])
    count = 0
    
    for _ in range(num_permutations):
        np.random.shuffle(combined)
        perm_sample1 = combined[:len(sample1)]
        perm_sample2 = combined[len(sample1):]
        perm_median_diff = np.median(perm_sample1) - np.median(perm_sample2)
        
        if abs(perm_median_diff) >= abs(observed_median_diff):
            count += 1
    
    p_value = count / num_permutations
    return p_value, observed_median_diff