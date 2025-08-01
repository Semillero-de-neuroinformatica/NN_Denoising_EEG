function subjects = obtain_subjects(root_dir)
    disp('Iniciando búsqueda de sujetos en el directorio raíz...');
    list_dirs = dir(root_dir);
    subjects = {};

    for i = 1:length(list_dirs)
        if list_dirs(i).isdir && ...
           ~strcmp(list_dirs(i).name, '.') && ...
           ~strcmp(list_dirs(i).name, '..') && ...
           contains(list_dirs(i).name, 'sub-')
            disp(['Encontrado sujeto: ', list_dirs(i).name]);

            % Buscar archivos .edf en 'ses-t1/eeg'
            ses_t1_path = fullfile(root_dir, list_dirs(i).name, 'ses-t1', 'eeg');
            if exist(ses_t1_path, 'dir')
                ses_t1 = dir(fullfile(ses_t1_path, '*.edf'));
                for j = 1:length(ses_t1)
                    disp(['Archivo encontrado en ses-t1: ', fullfile(ses_t1(j).folder, ses_t1(j).name)]);
                    subjects{end+1} = ses_t1(j);
                end
            else
                disp(['No se encontró la carpeta ses-t1/eeg para: ', list_dirs(i).name]);
            end

            % Buscar archivos .edf en 'ses-t2/eeg'
            ses_t2_path = fullfile(root_dir, list_dirs(i).name, 'ses-t2', 'eeg');
            if exist(ses_t2_path, 'dir')
                ses_t2 = dir(fullfile(ses_t2_path, '*.edf'));
                for j = 1:length(ses_t2)
                    disp(['Archivo encontrado en ses-t2: ', fullfile(ses_t2(j).folder, ses_t2(j).name)]);
                    subjects{end+1} = ses_t2(j);
                end
            else
                disp(['No se encontró la carpeta ses-t2/eeg para: ', list_dirs(i).name]);
            end
        end
    end
    disp('Búsqueda de sujetos finalizada.');
end

function preprocess(results_folder, file_path)
    disp(['Procesando archivo: ', fullfile(file_path.folder, file_path.name)]);

    [~, NAME, ~] = fileparts(file_path.name);
    NAME = strsplit(NAME, {'_'});
    NAME = NAME{1};

    % Crear carpeta específica para 'ses-t1' o 'ses-t2' según corresponda
    session_type = regexp(file_path.folder, 'ses-t[1-2]', 'match', 'once');
    if isempty(session_type)
        error('No se encontró el tipo de sesión en la ruta del archivo.');
    end

    results = fullfile(results_folder, NAME, session_type);
    if exist(results, 'dir')
        disp(['Carpeta ya existente. Saltando procesamiento para: ', NAME]);
        return;
    else
        mkdir(results);
        disp(['Carpeta creada: ', results]);
    end

    % Iniciar EEGLAB
    disp('Iniciando EEGLAB...');
    [ALLEEG, EEG, CURRENTSET, ALLCOM] = eeglab;

    % Cargar el archivo .edf
    disp(['Cargando archivo EDF: ', fullfile(file_path.folder, file_path.name)]);
    EEG = pop_biosig(fullfile(file_path.folder, file_path.name));

    [ALLEEG, EEG, CURRENTSET] = pop_newset(ALLEEG, EEG, 0, 'setname', strcat(NAME, '_raw'), 'gui', 'off');
    disp('Archivo cargado y nuevo set creado.');

    % Preprocesamiento adicional...
    disp('Iniciando preprocesamiento...');

    % Cargar los canales de la EEG
    EEG = pop_chanedit(EEG, 'lookup', which('BioSemi_SRM_template_64_locs.xyz'));
    [ALLEEG, EEG, CURRENTSET] = eeg_store(ALLEEG, EEG, CURRENTSET);
    
    % Referencia al promedio
    EEG = pop_reref(EEG, []);
    [ALLEEG, EEG, CURRENTSET] = pop_newset(ALLEEG, EEG, 2, 'setname', strcat(NAME, '_raw_ref'), 'gui', 'off');
    
    % Aplicar filtros
    EEG = pop_eegfiltnew(EEG, 'locutoff', 1); % Pasa alto
    EEG = pop_eegfiltnew(EEG, 'hicutoff', 80); % Pasa bajo
    EEG = pop_eegfiltnew(EEG, 'locutoff', 50, 'revfilt', 1); % Notch

    % Guardar canales originales
    original_chanlocs = EEG.chanlocs;

    % Remoción de canales malos
    EEG = pop_clean_rawdata(EEG, ...
        'FlatlineCriterion', 5, ...
        'ChannelCriterion', 0.8, ...
        'LineNoiseCriterion', 4, ...
        'Highpass', 'off');
    EEG = pop_interp(EEG, original_chanlocs, 'spherical');

    % Guardar dataset sin ICA
    ruta_clean = fullfile(results, [NAME, '_clean_interp.edf']);
    pop_writeeeg(EEG, ruta_clean, 'TYPE', 'EDF');
    
    % Analizar ICA
    EEG = pop_runica(EEG, 'icatype', 'runica', 'extended', 1, 'rndreset', 'yes');
    EEG = pop_iclabel(EEG, 'default');
    EEG = pop_icflag(EEG, [NaN NaN; 0.9 1; 0.9 1; NaN NaN; NaN NaN; NaN NaN; NaN NaN]);
    EEG = pop_subcomp(EEG, [], 0);

    % Guardar dataset con ICA
    ruta_ica = fullfile(results, [NAME, '_interp_ica.edf']);
    pop_writeeeg(EEG, ruta_ica, 'TYPE', 'EDF');

% Guardar dataset limpio
    ruta_clean = fullfile(results, [NAME, '_clean_interp.edf']);
    if exist(ruta_clean, 'file')
        disp(['Archivo ya existe: ', ruta_clean, '. No se sobreescribirá.']);
    else
        pop_writeeeg(EEG, ruta_clean, 'TYPE', 'EDF');
        disp(['Archivo limpio guardado en: ', ruta_clean]);
    end
end

function main()
    disp('Seleccionando carpeta para guardar resultados...');
    title_folder_window = "Seleccionar la carpeta donde desea almacenar los archivos";
    results_folder = uigetdir("", title_folder_window);

    if results_folder == 0
        error("No se seleccionó una carpeta para guardar los resultados.");
    end
    disp(['Carpeta seleccionada: ', results_folder]);

    % Obtener archivos .edf desde la carpeta de entrada
    input_folder = "../raw/ds003775/";
    disp(['Buscando archivos .edf en: ', input_folder]);
    subjects = obtain_subjects(input_folder);

    % Procesar cada archivo
    for i = 1:length(subjects)
        preprocess(results_folder, subjects{i});
    end
    disp('Pipeline completado.');
end

main();