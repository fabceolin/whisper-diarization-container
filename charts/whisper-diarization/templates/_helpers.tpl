{{- define "whisper-diarization.jobName" -}}
{{- printf "%s-diar" .Release.Name | trunc 52 | trimSuffix "-" -}}
{{- end -}}
