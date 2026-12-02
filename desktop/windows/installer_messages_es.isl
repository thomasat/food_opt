; Food Optimizer's installer copy in Spain Spanish (tú), layered on Inno
; Setup's Spanish.isl by setup.iss:
;   MessagesFile: "compiler:Languages\Spanish.isl,installer_messages_es.isl"
; The same keys as installer_messages.isl, each with the same %1, %n, [name],
; [ver] and & (tests/test_windows_installer.py checks them). UTF-8 with a
; BOM, which Inno Setup 6 reads as Unicode; LF line endings. [name] is Food
; Optimizer, [ver] its version, %1 Inno's argument, %n a new line, & an
; accelerator. Button names are Inno's Spanish: Siguiente, Instalar,
; Cancelar, Aceptar, Finalizar.

[Messages]
SetupAppTitle=Instalación de Food Optimizer
SetupWindowTitle=Instalar %1
UninstallAppTitle=Desinstalar Food Optimizer
UninstallAppFullTitle=Desinstalar %1
WelcomeLabel1=Instalar [name]
WelcomeLabel2=Versión [ver]. Funciona sin conexión.%n%nAl actualizar, tus proyectos se conservan.
WizardPreparing=Preparando
PreparingDesc=Preparando la instalación de [name].
CannotContinue=Haz clic en Cancelar para cerrar.
ApplicationsFound=Estas aplicaciones usan archivos que el instalador debe actualizar.
ApplicationsFound2=Estas aplicaciones usan archivos que el instalador debe actualizar.
CloseApplications=&Cerrarlas automáticamente
DontCloseApplications=&Dejarlas abiertas
ErrorCloseApplications=No se pudieron cerrar algunas aplicaciones. Ciérralas y haz clic en Siguiente.
WizardInstalling=Instalando
InstallingLabel=Instalando [name] en este PC.
StatusClosingApplications=Cerrando Food Optimizer
StatusCreateDirs=Creando carpetas
StatusExtractFiles=Copiando archivos
StatusCreateIcons=Añadiendo accesos directos
StatusCreateIniEntries=Guardando la configuración
StatusCreateRegistryEntries=Guardando la configuración
StatusSavingUninstall=Guardando los datos de desinstalación
StatusRunProgram=Terminando
StatusRollback=Deshaciendo los cambios
FinishedHeadingLabel=[name] está instalado
FinishedLabelNoIcons=Ábrelo desde Inicio.
FinishedLabel=Ábrelo desde Inicio.
ClickFinish=Haz clic en Finalizar para cerrar.
ExitSetupTitle=¿Dejar de instalar?
ExitSetupMessage=Food Optimizer aún no está instalado. ¿Dejar de instalar?
SetupAppRunningError=Cierra %1 y haz clic en Aceptar.
UninstallAppRunningError=Cierra %1 y haz clic en Aceptar.
ConfirmUninstall=¿Desinstalar %1? Tus proyectos se conservan.
UninstallStatusLabel=Desinstalando %1 de este PC.
UninstalledAll=%1 se ha desinstalado.%n%nTus proyectos siguen en tu carpeta de usuario, en FoodOptimizer.
UninstalledMost=%1 se ha desinstalado. Reinicia este PC para eliminar los últimos archivos.
UninstalledAndNeedsRestart=Reinicia este PC para terminar de desinstalar %1.
WinVersionTooLowError=Este PC no es compatible.%n%nNecesita Windows 10 (22H2) o Windows 11 de 64 bits.
OnlyOnTheseArchitectures=Este PC no es compatible.%n%nNecesita Windows 10 (22H2) o Windows 11 de 64 bits.
AdminPrivilegesRequired=Instalar para todos los usuarios requiere permisos de administrador.
PowerUserPrivilegesRequired=Instalar para todos los usuarios requiere permisos de administrador.
SetupFileCorrupt=Este instalador está dañado. Descárgalo de nuevo.
SetupFileCorruptOrWrongVer=Este instalador está dañado. Descárgalo de nuevo.
LdrCannotCreateTemp=El instalador no ha podido iniciarse. Libera espacio en disco y vuelve a intentarlo.
LdrCannotExecTemp=El instalador no ha podido iniciarse. Libera espacio en disco y vuelve a intentarlo.
ErrorReplacingExistingFile=No se ha podido reemplazar un archivo. Cierra Food Optimizer y vuelve a intentarlo.
DiskSpaceWarningTitle=No hay espacio suficiente
DiskSpaceWarning=Se necesitan %1 KB libres. Esta unidad tiene %2 KB.%n%n¿Continuar de todas formas?
WizardUninstalling=Desinstalando
StatusUninstalling=Desinstalando %1
AbortRetryIgnoreSelectAction=Elige qué hacer
AbortRetryIgnoreRetry=&Reintentar
AbortRetryIgnoreIgnore=&Continuar igualmente
AbortRetryIgnoreCancel=Dejar de instalar
FileAbortRetryIgnoreSkipNotRecommended=&Omitir (puede que no funcione)
RetryCancelSelectAction=Elige qué hacer
RetryCancelRetry=&Reintentar
RetryCancelCancel=&Cancelar
StatusRestartingApplications=Volviendo a abrir las aplicaciones cerradas
ShutdownBlockReasonInstallingApp=Instalando Food Optimizer.
ShutdownBlockReasonUninstallingApp=Desinstalando Food Optimizer.
UninstallOpenError=No se ha podido desinstalar Food Optimizer.%nEscribe a sohum.patnaik@fsi.org.
; Configuración > Aplicaciones: an all-users install beside the same
; account's per-user copy is named "Food Optimizer (todos los usuarios)".
UninstallDisplayNameMark=%1 (%2)
UninstallDisplayNameMarkAllUsers=todos los usuarios

[CustomMessages]
DesktopShortcut=Acceso directo en el escritorio
OpenApp=Abrir Food Optimizer
OpenStartHere=Abrir Empieza aquí
PrewarmStatus=Cargando los componentes de la aplicación
PrewarmFailed=Food Optimizer no ha podido cargar sus componentes.%n%nPide a TI que permita Food Optimizer o escribe a sohum.patnaik@fsi.org.
InstalledByIT=Lo ha instalado tu departamento de TI. Pide a TI que lo actualice.
SystemNeedsAllUsers=Instalar como SYSTEM requiere /ALLUSERS.
FolderTooLong=La ruta de esta carpeta de instalación es demasiado larga. Usa 80 caracteres como máximo.
NeedsSpace=Se necesitan %1 GB libres en este PC.
FolderNotOurs=Esta carpeta contiene otros archivos. Usa una carpeta vacía.
